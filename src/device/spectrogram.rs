use cubecl::prelude::*;

use super::{DeviceTensor, StftOutput, mel_filterbank, stft::PreparedStft, window};
use crate::{
    config::{MelConfig, StftConfig},
    util::{cube_2d_count_and_dims, cube_count_and_dim_1d},
};

/// `re² + im²`, or its square root.
#[cube(launch_unchecked)]
fn spectrogram_kernel<F: Float>(
    real: &[F],
    imag: &[F],
    output: &mut [F],
    #[comptime] magnitude: bool,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let (re, im) = (real[ABSOLUTE_POS], imag[ABSOLUTE_POS]);
    let power = re * re + im * im;
    if comptime!(magnitude) {
        output[ABSOLUTE_POS] = power.sqrt();
    } else {
        output[ABSOLUTE_POS] = power;
    }
}

/// Power spectrogram `re² + im²`, same shape as the STFT parts.
pub fn power_spectrogram<F: Float + CubeElement>(stft: &StftOutput<F>) -> DeviceTensor<F> {
    spectrogram("device::power_spectrogram", stft, false)
}

/// Magnitude (amplitude) spectrogram `sqrt(re² + im²)`, same shape as the STFT parts.
pub fn magnitude_spectrogram<F: Float + CubeElement>(stft: &StftOutput<F>) -> DeviceTensor<F> {
    spectrogram("device::magnitude_spectrogram", stft, true)
}

fn spectrogram<F: Float + CubeElement>(
    name: &str,
    stft: &StftOutput<F>,
    magnitude: bool,
) -> DeviceTensor<F> {
    assert_eq!(
        stft.real.shape(),
        stft.imag.shape(),
        "{name}: real and imag must have the same shape"
    );
    let output = DeviceTensor::<F>::empty(stft.real.client(), stft.real.shape());
    if output.is_empty() {
        return output;
    }
    let (count, dim) = cube_count_and_dim_1d(output.len());
    unsafe {
        spectrogram_kernel::launch_unchecked::<F>(
            stft.real.client(),
            count,
            dim,
            stft.real.buffer_arg(),
            stft.imag.buffer_arg(),
            output.buffer_arg(),
            magnitude,
        );
    }
    output
}

/// out[b, m, t] = Σ_f filterbank[m, f] · spec[b, f, t]
#[cube(launch_unchecked)]
fn apply_filterbank_kernel<F: Float>(
    filterbank: &Tensor<F>,
    spec: &Tensor<F>,
    output: &mut Tensor<F>,
) {
    let t = ABSOLUTE_POS_X as usize;
    let m = ABSOLUTE_POS_Y as usize;
    let b = ABSOLUTE_POS_Z as usize;
    if b >= output.shape(0) || m >= output.shape(1) || t >= output.shape(2) {
        terminate!();
    }

    let mut acc = F::new(0.0_f32);
    for f in 0..filterbank.shape(1) {
        acc += filterbank[m * filterbank.stride(0) + f * filterbank.stride(1)]
            * spec[b * spec.stride(0) + f * spec.stride(1) + t * spec.stride(2)];
    }
    let idx = b * output.stride(0) + m * output.stride(1) + t * output.stride(2);
    output[idx] = acc;
}

/// Applies a `[n_mels, n_freqs]` filterbank to a `[batch, n_freqs, n_frames]` spectrogram,
/// giving `[batch, n_mels, n_frames]`.
pub fn apply_filterbank<F: Float + CubeElement>(
    filterbank: &DeviceTensor<F>,
    spec: &DeviceTensor<F>,
) -> DeviceTensor<F> {
    let (&[n_mels, n_freqs], &[batch, spec_freqs, n_frames]) = (filterbank.shape(), spec.shape())
    else {
        panic!(
            "device::apply_filterbank: expected filterbank [n_mels, n_freqs] and spec \
             [batch, n_freqs, n_frames], got {:?} and {:?}",
            filterbank.shape(),
            spec.shape()
        );
    };
    assert_eq!(
        n_freqs, spec_freqs,
        "device::apply_filterbank: filterbank has {n_freqs} frequencies, spec has {spec_freqs}"
    );
    assert!(
        batch <= 65_535,
        "device::apply_filterbank: batch must be <= 65535, got {batch}"
    );

    let client = spec.client();
    let output = DeviceTensor::<F>::empty(client, [batch, n_mels, n_frames]);
    if output.is_empty() {
        return output;
    }
    let (count, dim) = cube_2d_count_and_dims(n_frames as u32, n_mels as u32);
    let CubeCount::Static(cubes_x, cubes_y, _) = count else {
        unreachable!("cube_2d_count_and_dims returns a static count")
    };
    unsafe {
        apply_filterbank_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(cubes_x, cubes_y, batch as u32),
            dim,
            filterbank.tensor_arg(),
            spec.tensor_arg(),
            output.tensor_arg(),
        );
    }
    output
}

/// A mel spectrogram with its window and filterbank prepared once, for repeated use on
/// one device.
#[derive(Clone, Debug)]
pub struct MelSpectrogram<F> {
    stft: PreparedStft<F>,
    filterbank: DeviceTensor<F>,
}

impl<F: Float + CubeElement> MelSpectrogram<F> {
    pub fn new(client: &Client, stft_config: &StftConfig, mel_config: &MelConfig) -> Self {
        assert!(
            stft_config.onesided,
            "device::melspectrogram: onesided must be true (the mel filterbank covers 1 + n_fft / 2 bins)"
        );
        Self {
            stft: PreparedStft::new(
                &window::<F>(client, stft_config.window, stft_config.window_len()),
                stft_config,
            ),
            filterbank: mel_filterbank::<F>(client, stft_config.n_fft, mel_config),
        }
    }

    /// `[batch, samples]` → `[batch, n_mels, n_frames]`. `signals` must be on the same device.
    pub fn compute(&self, signals: &DeviceTensor<F>) -> DeviceTensor<F> {
        let spec = self.stft.compute(signals);
        apply_filterbank(&self.filterbank, &power_spectrogram(&spec))
    }

    pub fn window(&self) -> &DeviceTensor<F> {
        self.stft.window()
    }

    pub fn filterbank(&self) -> &DeviceTensor<F> {
        &self.filterbank
    }
}

/// Mel spectrogram of a batch of signals (like `librosa.feature.melspectrogram` with
/// power 2). `signals` is `[batch, samples]`; returns `[batch, n_mels, n_frames]`.
///
/// Builds the window and filterbank on every call; use [`MelSpectrogram`] to reuse them.
pub fn melspectrogram<F: Float + CubeElement>(
    signals: &DeviceTensor<F>,
    stft_config: &StftConfig,
    mel_config: &MelConfig,
) -> DeviceTensor<F> {
    MelSpectrogram::new(signals.client(), stft_config, mel_config).compute(signals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{PadMode, Window};
    use crate::{
        device::{hann_window, mel_filterbank, stft},
        test_utils::{assert_close, reference_stft, test_client},
    };

    fn signal(seed: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (2.0 * core::f32::consts::PI * 440.0 * seed * t).sin()
                    + 0.5 * (2.0 * core::f32::consts::PI * 2_500.0 * t).cos()
            })
            .collect()
    }

    fn max_abs(v: &[f32]) -> f32 {
        v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
    }

    #[test]
    fn test_power_spectrogram() {
        let client = test_client();
        let signals = DeviceTensor::from_slice(&client, &signal(1.0, 2048), [1, 2048]);
        let window = hann_window::<f32>(&client, 256);
        let config = StftConfig {
            n_fft: 256,
            hop_length: 64,
            ..Default::default()
        };
        let out = stft(&signals, &window, &config);
        let power = power_spectrogram(&out);
        assert_eq!(power.shape(), out.real.shape());

        let expected: Vec<f32> = out
            .real
            .to_vec()
            .iter()
            .zip(out.imag.to_vec())
            .map(|(r, i)| r * r + i * i)
            .collect();
        assert_close(&power.to_vec(), &expected, 1e-4 * max_abs(&expected));
    }

    #[test]
    fn test_apply_filterbank_small() {
        let client = test_client();
        let w = DeviceTensor::<f32>::from_slice(&client, &[1., 0., 1., 0., 2., 0.], [2, 3]);
        let spec = DeviceTensor::<f32>::from_slice(&client, &[1., 2., 3., 4., 5., 6.], [1, 3, 2]);
        let out = apply_filterbank(&w, &spec);
        assert_eq!(out.shape(), &[1, 2, 2]);
        assert_eq!(out.to_vec(), vec![6., 8., 6., 8.]);
    }

    #[test]
    #[should_panic(expected = "device::apply_filterbank")]
    fn test_apply_filterbank_shape_mismatch_panics() {
        let client = test_client();
        let w = DeviceTensor::<f32>::from_slice(&client, &[0.0; 6], [2, 3]);
        let spec = DeviceTensor::<f32>::from_slice(&client, &[0.0; 8], [1, 4, 2]);
        apply_filterbank(&w, &spec);
    }

    #[test]
    fn test_melspectrogram_matches_cpu_pipeline() {
        let client = test_client();
        let rows = [signal(1.0, 4096), signal(3.0, 4096)];
        let signals = DeviceTensor::from_slice(&client, &rows.concat(), [2, 4096]);
        let stft_config = StftConfig {
            n_fft: 512,
            hop_length: 128,
            pad_mode: PadMode::Reflect,
            ..Default::default()
        };
        let mel_config = MelConfig {
            sample_rate: 16_000.0,
            n_mels: 40,
            ..Default::default()
        };

        let mel = melspectrogram(&signals, &stft_config, &mel_config);
        assert_eq!(mel.shape(), &[2, 40, 33]);
        let mel = mel.to_vec();

        let window = hann_window::<f32>(&client, 512).to_vec();
        let fb = mel_filterbank::<f32>(&client, 512, &mel_config).to_vec();
        let (n_mels, n_freqs, n_frames) = (40, 257, 33);
        for (b, row) in rows.iter().enumerate() {
            let (re, im, _) = reference_stft(row, &window, 512, 128, true, true);
            let power: Vec<f32> = re.iter().zip(&im).map(|(r, i)| r * r + i * i).collect();
            let mut expected = vec![0.0f32; n_mels * n_frames];
            for m in 0..n_mels {
                for t in 0..n_frames {
                    expected[m * n_frames + t] = (0..n_freqs)
                        .map(|f| fb[m * n_freqs + f] * power[f * n_frames + t])
                        .sum();
                }
            }
            let actual = &mel[b * n_mels * n_frames..(b + 1) * n_mels * n_frames];
            assert_close(actual, &expected, 1e-3 * max_abs(&expected));
        }
    }

    #[test]
    #[should_panic(expected = "device::melspectrogram: onesided must be true")]
    fn test_melspectrogram_rejects_two_sided() {
        let client = test_client();
        let signals = DeviceTensor::<f32>::from_slice(&client, &[0.0; 1024], [1, 1024]);
        let stft_config = StftConfig {
            n_fft: 256,
            hop_length: 64,
            onesided: false,
            ..Default::default()
        };
        melspectrogram(&signals, &stft_config, &MelConfig::default());
    }

    #[test]
    fn test_prepared_melspectrogram_matches_function() {
        let client = test_client();
        let stft_config = StftConfig {
            n_fft: 512,
            hop_length: 128,
            ..Default::default()
        };
        let mel_config = MelConfig {
            sample_rate: 16_000.0,
            n_mels: 40,
            ..Default::default()
        };
        let prepared = MelSpectrogram::<f32>::new(&client, &stft_config, &mel_config);
        assert_eq!(prepared.window().shape(), &[512]);
        assert_eq!(prepared.filterbank().shape(), &[40, 257]);

        for seed in [1.0, 2.0] {
            let signals = DeviceTensor::from_slice(&client, &signal(seed, 4096), [1, 4096]);
            let expected = melspectrogram(&signals, &stft_config, &mel_config).to_vec();
            assert_eq!(prepared.compute(&signals).to_vec(), expected);
        }
    }

    #[test]
    fn test_mel_uses_win_length() {
        let client = test_client();
        let stft_config = StftConfig {
            n_fft: 512,
            win_length: Some(400),
            hop_length: 160,
            ..Default::default()
        };
        let mel_config = MelConfig {
            sample_rate: 16_000.0,
            n_mels: 40,
            ..Default::default()
        };
        let signals = DeviceTensor::from_slice(&client, &signal(1.0, 4096), [1, 4096]);

        let prepared = MelSpectrogram::<f32>::new(&client, &stft_config, &mel_config);
        assert_eq!(prepared.window().shape(), &[400]);
        let spec = stft(&signals, &hann_window::<f32>(&client, 400), &stft_config);
        let expected = apply_filterbank(
            &mel_filterbank::<f32>(&client, 512, &mel_config),
            &power_spectrogram(&spec),
        );
        assert_eq!(prepared.compute(&signals).to_vec(), expected.to_vec());
    }

    #[test]
    fn test_magnitude_spectrogram() {
        let client = test_client();
        let out = StftOutput {
            real: DeviceTensor::<f32>::from_slice(&client, &[3.0, 0.0, -5.0], [1, 1, 3]),
            imag: DeviceTensor::<f32>::from_slice(&client, &[4.0, 0.0, 12.0], [1, 1, 3]),
        };
        let magnitude = magnitude_spectrogram(&out);
        assert_eq!(magnitude.shape(), &[1, 1, 3]);
        assert_close(&magnitude.to_vec(), &[5.0, 0.0, 13.0], 1e-5);
    }

    #[test]
    fn test_mel_uses_configured_window() {
        let client = test_client();
        let hann = StftConfig {
            n_fft: 512,
            hop_length: 160,
            ..Default::default()
        };
        let hamming = StftConfig {
            window: Window::Hamming,
            ..hann.clone()
        };
        let mel_config = MelConfig {
            sample_rate: 16_000.0,
            n_mels: 40,
            ..Default::default()
        };
        let signals = DeviceTensor::from_slice(&client, &signal(1.0, 4096), [1, 4096]);

        let actual = melspectrogram(&signals, &hamming, &mel_config).to_vec();
        let samples = window::<f32>(&client, Window::Hamming, 512);
        let expected = apply_filterbank(
            &mel_filterbank::<f32>(&client, 512, &mel_config),
            &power_spectrogram(&stft(&signals, &samples, &hamming)),
        );
        assert_eq!(actual, expected.to_vec());
        assert_ne!(
            actual,
            melspectrogram(&signals, &hann, &mel_config).to_vec()
        );
    }

    #[test]
    #[should_panic(
        expected = "device::magnitude_spectrogram: real and imag must have the same shape"
    )]
    fn test_magnitude_rejects_different_shapes() {
        let client = test_client();
        magnitude_spectrogram(&StftOutput {
            real: DeviceTensor::<f32>::from_slice(&client, &[1.0; 4], [1, 1, 4]),
            imag: DeviceTensor::<f32>::from_slice(&client, &[1.0; 2], [1, 1, 2]),
        });
    }
}
