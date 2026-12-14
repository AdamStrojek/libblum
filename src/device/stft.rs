use cubecl::prelude::*;

use super::{
    DeviceTensor,
    fft::{FftPlan, FrameLayout, launch_stft},
    length::pad_center,
};
use crate::{
    config::{PadMode, StftConfig},
    util::{cube_2d_count_and_dims, cube_count_and_dim_1d},
};

/// Real and imaginary parts of an STFT, each `[batch, n_freqs, n_frames]`.
#[derive(Clone, Debug)]
pub struct StftOutput<F> {
    pub real: DeviceTensor<F>,
    pub imag: DeviceTensor<F>,
}

/// Pads every row of a `[batch, samples]` buffer by `pad` on both sides.
#[cube(launch_unchecked)]
fn pad_kernel<F: Float>(
    input: &[F],
    output: &mut [F],
    samples: u32,
    pad: u32,
    #[comptime] mode: PadMode,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let samples = samples as usize;
    let pad = pad as usize;
    let padded = samples + 2 * pad;
    let row = ABSOLUTE_POS / padded;
    let j = ABSOLUTE_POS % padded;

    if j >= pad && j < pad + samples {
        output[ABSOLUTE_POS] = input[row * samples + j - pad];
    } else {
        match mode {
            PadMode::Constant => output[ABSOLUTE_POS] = F::new(0.0_f32),
            PadMode::Reflect => {
                // Mirror around the first and last sample, without repeating them.
                let src = if j < pad {
                    pad - j
                } else {
                    2 * (samples - 1) - (j - pad)
                };
                output[ABSOLUTE_POS] = input[row * samples + src];
            }
            PadMode::Edge => {
                let src = if j < pad { 0usize } else { samples - 1 };
                output[ABSOLUTE_POS] = input[row * samples + src];
            }
        }
    }
}

/// One unit per (frequency, frame, batch) computes a windowed DFT bin. Slow, but works for any
/// `n_fft`.
#[cube(launch_unchecked)]
fn dft_stft_kernel<F: Float>(
    input: &[F],
    window: &[F],
    real: &mut Tensor<F>,
    imag: &mut Tensor<F>,
    #[comptime] n_fft: usize,
    hop_length: u32,
    padded_len: u32,
) {
    let f = ABSOLUTE_POS_X as usize;
    let t = ABSOLUTE_POS_Y as usize;
    let b = ABSOLUTE_POS_Z as usize;
    if b >= real.shape(0) || f >= real.shape(1) || t >= real.shape(2) {
        terminate!();
    }

    let start = b * (padded_len as usize) + t * (hop_length as usize);
    let angle_step = F::new(-2.0_f32 * core::f32::consts::PI) / F::cast_from(n_fft);
    let mut re = F::new(0.0_f32);
    let mut im = F::new(0.0_f32);
    // `(k * f) % n_fft`, kept as a running value so that the product cannot overflow u32. The small
    // exact phase also keeps f32 accurate for large n_fft.
    let mut phase = 0usize;
    for k in 0..n_fft {
        let x = input[start + k] * window[k];
        let angle = angle_step * F::cast_from(phase);
        re += x * F::cos(angle);
        im += x * F::sin(angle);
        phase = (phase + f) % n_fft;
    }

    let idx = b * real.stride(0) + f * real.stride(1) + t * real.stride(2);
    real[idx] = re;
    imag[idx] = im;
}

/// Short-time Fourier transform of a batch of signals.
///
/// `signals` is `[batch, samples]` (or `[samples]` for a single signal) and `window` is
/// `[win_length]` (`[n_fft]` by default). Returns real and imaginary parts, each
/// `[batch, n_freqs, n_frames]`, like `librosa.stft`. Use
/// [`PadMode::Reflect`] for the results of `torch.stft`.
///
/// Even `n_fft` whose half is a product of 2, 3 and 5 (such as 400, 512 or 2048) use an FFT, as
/// long as a frame fits in the GPU's workgroup memory (`n_fft` up to at least 4096). Other sizes
/// give equally valid results, but are much slower.
pub fn stft<F: Float + CubeElement>(
    signals: &DeviceTensor<F>,
    window: &DeviceTensor<F>,
    config: &StftConfig,
) -> StftOutput<F> {
    PreparedStft::new(window, config).compute(signals)
}

/// Everything [`stft`] needs besides the signals, for repeated use.
#[derive(Clone, Debug)]
pub(crate) struct PreparedStft<F> {
    config: StftConfig,
    window: DeviceTensor<F>,
    /// `window` padded to `n_fft`.
    pub frame_window: DeviceTensor<F>,
    /// The plan and its twiddles; `None` if `n_fft` needs the slow DFT.
    pub fft: Option<(FftPlan, DeviceTensor<f32>)>,
}

impl<F: Float + CubeElement> PreparedStft<F> {
    pub fn new(window: &DeviceTensor<F>, config: &StftConfig) -> Self {
        Self::for_function("device::stft", window, config)
    }

    /// `name` is the function that panic messages refer to.
    pub fn for_function(name: &str, window: &DeviceTensor<F>, config: &StftConfig) -> Self {
        let n_fft = config.n_fft;
        assert!(n_fft > 0, "{name}: n_fft must be > 0");
        assert!(config.hop_length > 0, "{name}: hop_length must be > 0");
        let win_length = config.window_len();
        assert!(
            (1..=n_fft).contains(&win_length),
            "{name}: win_length must be in 1..=n_fft (n_fft = {n_fft}), got {win_length}"
        );
        assert_eq!(
            window.shape(),
            &[win_length],
            "{name}: window must have shape [win_length] = [{win_length}]"
        );

        let client = window.client();
        let shared_memory = client.properties().hardware.max_shared_memory_size;
        let fft = FftPlan::new(n_fft, core::mem::size_of::<F>(), shared_memory).map(|plan| {
            let twiddles = DeviceTensor::from_slice(client, &plan.twiddles(), [2 * n_fft]);
            (plan, twiddles)
        });
        Self {
            config: config.clone(),
            window: window.clone(),
            frame_window: pad_center(window, n_fft),
            fft,
        }
    }

    /// Whether `n_fft` is computed with the FFT instead of the slow DFT.
    pub fn uses_fft(&self) -> bool {
        self.fft.is_some()
    }

    pub fn window(&self) -> &DeviceTensor<F> {
        &self.window
    }

    pub fn compute(&self, signals: &DeviceTensor<F>) -> StftOutput<F> {
        let StftConfig {
            n_fft,
            hop_length,
            center,
            onesided,
            pad_mode,
            ..
        } = self.config;
        let (batch, samples) = match *signals.shape() {
            [samples] => (1, samples),
            [batch, samples] => (batch, samples),
            ref shape => panic!("device::stft: signals must be [batch, samples], got {shape:?}"),
        };
        let client = signals.client();

        assert!(samples > 0, "device::stft: signals must not be empty");
        let padded = if center {
            let pad = n_fft / 2;
            assert!(
                samples > pad || pad_mode != PadMode::Reflect,
                "device::stft: signal too short for reflect padding ({samples} samples, need > {pad})"
            );
            pad_signals(signals, batch, samples, pad, pad_mode)
        } else {
            assert!(
                samples >= n_fft,
                "device::stft: signal too short ({samples} samples, need >= n_fft = {n_fft})"
            );
            signals.clone().reshape([batch, samples])
        };
        let padded_len = padded.shape()[1];

        let n_freqs = if onesided { n_fft / 2 + 1 } else { n_fft };
        let n_frames = 1 + (padded_len - n_fft) / hop_length;
        let out = StftOutput {
            real: DeviceTensor::<F>::empty(client, [batch, n_freqs, n_frames]),
            imag: DeviceTensor::<F>::empty(client, [batch, n_freqs, n_frames]),
        };
        if out.real.is_empty() {
            return out;
        }

        match &self.fft {
            Some((plan, twiddles)) => launch_stft(
                plan,
                twiddles,
                &padded,
                &self.frame_window,
                &out.real,
                &out.imag,
                &FrameLayout {
                    batch,
                    n_frames,
                    hop_length,
                    samples: padded_len,
                    onesided,
                },
            ),
            None => self.launch_dft(&padded, &out),
        }
        out
    }

    fn launch_dft(&self, padded: &DeviceTensor<F>, out: &StftOutput<F>) {
        let (&[batch, padded_len], &[_, n_freqs, n_frames]) = (padded.shape(), out.real.shape())
        else {
            unreachable!("compute passes [batch, samples] and [batch, n_freqs, n_frames]")
        };
        assert!(
            batch <= 65_535,
            "device::stft: batch must be <= 65535, got {batch}"
        );
        let (count, dim) = cube_2d_count_and_dims(n_freqs as u32, n_frames as u32);
        let CubeCount::Static(cubes_x, cubes_y, _) = count else {
            unreachable!("cube_2d_count_and_dims returns a static count")
        };
        unsafe {
            dft_stft_kernel::launch_unchecked::<F>(
                padded.client(),
                CubeCount::Static(cubes_x, cubes_y, batch as u32),
                dim,
                padded.buffer_arg(),
                self.frame_window.buffer_arg(),
                out.real.tensor_arg(),
                out.imag.tensor_arg(),
                self.config.n_fft,
                self.config.hop_length as u32,
                padded_len as u32,
            );
        }
    }
}

fn pad_signals<F: Float + CubeElement>(
    signals: &DeviceTensor<F>,
    batch: usize,
    samples: usize,
    pad: usize,
    mode: PadMode,
) -> DeviceTensor<F> {
    let client = signals.client();
    let padded = DeviceTensor::<F>::empty(client, [batch, samples + 2 * pad]);
    if padded.is_empty() {
        return padded;
    }
    let (count, dim) = cube_count_and_dim_1d(padded.len());
    unsafe {
        pad_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            signals.buffer_arg(),
            padded.buffer_arg(),
            samples as u32,
            pad as u32,
            mode,
        );
    }
    padded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        device::hann_window,
        test_utils::{
            assert_bins_close, assert_close, high_bin_signal, reference_stft, test_client,
        },
    };

    fn sine(freq: f32, sr: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|t| (2.0 * core::f32::consts::PI * freq * t as f32 / sr).sin())
            .collect()
    }

    /// Slice `[b, :, :]` of a `[batch, freqs, frames]` buffer.
    fn row(data: &[f32], b: usize, per_row: usize) -> &[f32] {
        &data[b * per_row..(b + 1) * per_row]
    }

    #[test]
    fn test_batch_matches_reference_per_row() {
        let client = test_client();
        let rows: Vec<Vec<f32>> = [440.0, 1000.0, 3000.0]
            .iter()
            .map(|&f| sine(f, 16_000.0, 1000))
            .collect();
        let flat: Vec<f32> = rows.concat();
        let signals = DeviceTensor::from_slice(&client, &flat, [3, 1000]);
        let window = hann_window::<f32>(&client, 256);
        let config = StftConfig {
            n_fft: 256,
            hop_length: 64,
            pad_mode: PadMode::Reflect,
            ..Default::default()
        };

        let out = stft(&signals, &window, &config);
        assert_eq!(out.real.shape(), &[3, 129, 16]);
        assert_eq!(out.imag.shape(), &[3, 129, 16]);

        let (real, imag) = (out.real.to_vec(), out.imag.to_vec());
        let host_window = window.to_vec();
        for (b, signal) in rows.iter().enumerate() {
            let (ref_real, ref_imag, shape) =
                reference_stft(signal, &host_window, 256, 64, true, true);
            assert_eq!(shape, [129, 16]);
            assert_close(row(&real, b, 129 * 16), &ref_real, 1e-2);
            assert_close(row(&imag, b, 129 * 16), &ref_imag, 1e-2);
        }
    }

    #[test]
    fn test_default_config_matches_reference() {
        let client = test_client();
        let sr = 22_050.0f32;
        let signal: Vec<f32> = (0..22_050)
            .map(|i| {
                let t = i as f32 / sr;
                (2.0 * core::f32::consts::PI * (100.0 + 2000.0 * t) * t).sin()
            })
            .collect();
        let config = StftConfig::default();
        let signals = DeviceTensor::from_slice(&client, &signal, [1, signal.len()]);
        let window = hann_window::<f32>(&client, config.n_fft);

        let start = std::time::Instant::now();
        let out = stft(&signals, &window, &config);
        let real = out.real.to_vec();
        let elapsed = start.elapsed();
        eprintln!("default-config stft (first call, incl. compile): {elapsed:?}");
        assert!(elapsed.as_secs() < 30, "first call took {elapsed:?}");
        assert_eq!(out.real.shape(), &[1, 1025, 44]);

        // The default pads with zeros.
        let padded = [vec![0.0; 1024], signal, vec![0.0; 1024]].concat();
        let (ref_real, ref_imag, _) =
            reference_stft(&padded, &window.to_vec(), 2048, 512, false, true);
        let scale = ref_real
            .iter()
            .chain(&ref_imag)
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert_close(&real, &ref_real, 1e-3 * scale);
        assert_close(&out.imag.to_vec(), &ref_imag, 1e-3 * scale);
    }

    #[test]
    fn test_not_centered_batch() {
        let client = test_client();
        let first: Vec<f32> = (0..80).map(|x| x as f32).collect();
        let second: Vec<f32> = first.iter().map(|x| x * 2.0).collect();
        let signals =
            DeviceTensor::from_slice(&client, &[first.clone(), second.clone()].concat(), [2, 80]);
        let window = hann_window::<f32>(&client, 40);
        let config = StftConfig {
            n_fft: 40,
            hop_length: 16,
            center: false,
            onesided: true,
            ..Default::default()
        };

        let out = stft(&signals, &window, &config);
        assert_eq!(out.real.shape(), &[2, 21, 3]);
        let (real, imag) = (out.real.to_vec(), out.imag.to_vec());
        for (b, signal) in [first, second].iter().enumerate() {
            let (ref_real, ref_imag, _) =
                reference_stft(signal, &window.to_vec(), 40, 16, false, true);
            assert_close(row(&real, b, 21 * 3), &ref_real, 1e-3);
            assert_close(row(&imag, b, 21 * 3), &ref_imag, 1e-3);
        }
    }

    #[test]
    #[should_panic(expected = "device::stft: hop_length must be > 0")]
    fn test_zero_hop_panics() {
        let client = test_client();
        let signals = DeviceTensor::<f32>::from_slice(&client, &[0.0; 100], [1, 100]);
        let window = hann_window::<f32>(&client, 40);
        let config = StftConfig {
            n_fft: 40,
            hop_length: 0,
            ..Default::default()
        };
        stft(&signals, &window, &config);
    }

    /// Deterministic noise, different for every seed.
    fn noise(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 + seed * 104_729) % 1009) as f32 / 1009.0 - 0.4)
            .collect()
    }

    /// Compares a batch of two signals with the f64 reference; `tolerance` is relative to the
    /// largest reference value.
    fn assert_matches_reference(n_fft: usize, onesided: bool, tolerance: f32) {
        let client = test_client();
        let samples = 3 * n_fft + 5;
        let hop = n_fft.div_ceil(3);
        let rows = [noise(samples, 1), noise(samples, 2)];
        // Asymmetric and without zeros, so that misplaced samples show up.
        let window: Vec<f32> = (0..n_fft)
            .map(|i| 1.0 - 0.7 * i as f32 / n_fft as f32)
            .collect();
        let config = StftConfig {
            n_fft,
            hop_length: hop,
            center: true,
            onesided,
            pad_mode: PadMode::Reflect,
            ..Default::default()
        };

        let out = stft(
            &DeviceTensor::from_slice(&client, &rows.concat(), [2, samples]),
            &DeviceTensor::from_slice(&client, &window, [n_fft]),
            &config,
        );
        let (real, imag) = (out.real.to_vec(), out.imag.to_vec());
        for (b, signal) in rows.iter().enumerate() {
            let (ref_real, ref_imag, [freqs, frames]) =
                reference_stft(signal, &window, n_fft, hop, true, onesided);
            assert_eq!(out.real.shape(), &[2, freqs, frames], "n_fft {n_fft}");
            let peak = ref_real
                .iter()
                .chain(&ref_imag)
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let per_row = freqs * frames;
            for (actual, expected) in [(&real, &ref_real), (&imag, &ref_imag)] {
                let error = row(actual, b, per_row)
                    .iter()
                    .zip(expected)
                    .fold(0.0f32, |m, (a, e)| m.max((a - e).abs()));
                assert!(
                    error <= tolerance * peak,
                    "n_fft {n_fft}, row {b}: error {error}, peak {peak}"
                );
            }
        }
    }

    #[test]
    fn test_fft_sizes_match_reference() {
        for n_fft in [4, 6, 8, 10, 30, 64, 400, 480, 512, 1024, 2048, 4096] {
            assert_matches_reference(n_fft, true, 2e-6);
        }
    }

    #[test]
    fn test_fallback_sizes_match_reference() {
        for n_fft in [1, 2, 7, 14, 257, 441, 2051] {
            assert_matches_reference(n_fft, true, 1e-5);
        }
    }

    #[test]
    fn test_frame_larger_than_shared_memory() {
        // A size the FFT could factor, but no GPU has the shared memory for it. The product of
        // the frequency and sample indices does not fit in u32.
        let client = test_client();
        let n_fft = 72_000;
        let frame = high_bin_signal(n_fft);
        let config = StftConfig {
            n_fft,
            center: false,
            onesided: false,
            ..Default::default()
        };
        let out = stft(
            &DeviceTensor::from_slice(&client, &frame, [n_fft]),
            &DeviceTensor::from_slice(&client, &vec![1.0; n_fft], [n_fft]),
            &config,
        );
        assert_bins_close(&frame, &out.real.to_vec(), &out.imag.to_vec(), 1e-4);
    }

    #[test]
    fn test_fft_two_sided() {
        for n_fft in [400, 512] {
            assert_matches_reference(n_fft, false, 2e-6);
        }
    }

    #[test]
    fn test_many_frames() {
        // More frames than cubes allowed in one dispatch dimension.
        let client = test_client();
        let samples = 70_000;
        let signal = noise(samples, 3);
        let window = vec![1.0f32; 16];
        let config = StftConfig {
            n_fft: 16,
            hop_length: 1,
            center: false,
            onesided: true,
            ..Default::default()
        };
        let out = stft(
            &DeviceTensor::from_slice(&client, &signal, [samples]),
            &DeviceTensor::from_slice(&client, &window, [16]),
            &config,
        );
        let frames = samples - 15;
        assert_eq!(out.real.shape(), &[1, 9, frames]);
        let (ref_real, ref_imag, _) =
            reference_stft(&signal[samples - 16..], &window, 16, 1, false, true);
        let last = |data: Vec<f32>| -> Vec<f32> {
            (0..9).map(|f| data[f * frames + frames - 1]).collect()
        };
        assert_close(&last(out.real.to_vec()), &ref_real, 1e-5);
        assert_close(&last(out.imag.to_vec()), &ref_imag, 1e-5);
    }

    #[test]
    fn test_400_uses_fft() {
        let client = test_client();
        let uses_fft = |n_fft: usize| {
            let config = StftConfig {
                n_fft,
                ..Default::default()
            };
            PreparedStft::new(&hann_window::<f32>(&client, n_fft), &config).uses_fft()
        };
        assert!(uses_fft(400));
        assert!(!uses_fft(441));
    }

    fn short_window_config(n_fft: usize, win_length: usize) -> StftConfig {
        StftConfig {
            n_fft,
            win_length: Some(win_length),
            hop_length: n_fft / 4,
            pad_mode: PadMode::Reflect,
            ..Default::default()
        }
    }

    /// A short window must act like the same window with `left` and `right` zeros around it.
    fn assert_window_padding(n_fft: usize, win_length: usize, left: usize, right: usize) {
        let client = test_client();
        let signal = noise(4 * n_fft, 1);
        let window: Vec<f32> = (0..win_length).map(|i| 1.0 + i as f32).collect();
        let padded = [vec![0.0; left], window.clone(), vec![0.0; right]].concat();
        let config = short_window_config(n_fft, win_length);

        let out = stft(
            &DeviceTensor::from_slice(&client, &signal, [signal.len()]),
            &DeviceTensor::from_slice(&client, &window, [win_length]),
            &config,
        );
        let (ref_real, ref_imag, _) =
            reference_stft(&signal, &padded, n_fft, config.hop_length, true, true);
        let peak = ref_real
            .iter()
            .chain(&ref_imag)
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert_close(&out.real.to_vec(), &ref_real, 2e-6 * peak);
        assert_close(&out.imag.to_vec(), &ref_imag, 2e-6 * peak);
    }

    #[test]
    fn test_short_window_is_centred() {
        assert_window_padding(512, 400, 56, 56);
    }

    #[test]
    fn test_odd_padding() {
        assert_window_padding(8, 5, 1, 2);
    }

    fn stft_with_win_length(win_length: usize) {
        let client = test_client();
        let signals = DeviceTensor::<f32>::from_slice(&client, &[0.0; 1024], [1024]);
        let window = hann_window::<f32>(&client, win_length);
        stft(&signals, &window, &short_window_config(512, win_length));
    }

    #[test]
    #[should_panic(expected = "device::stft: win_length must be in 1..=n_fft")]
    fn test_rejects_zero_win_length() {
        stft_with_win_length(0);
    }

    #[test]
    #[should_panic(expected = "device::stft: win_length must be in 1..=n_fft")]
    fn test_rejects_win_length_above_n_fft() {
        stft_with_win_length(513);
    }

    #[test]
    fn test_pad_modes_match_numpy() {
        // numpy.fft.rfft of the windowed frames of numpy.pad(x, 4, mode=...), bin 1 of frames 0
        // and 5. librosa 1.0.1 gives the same, except for the last frame with "reflect": it cuts
        // the signal before padding and reflects too few samples. torch.stft agrees with NumPy.
        let cases = [
            (
                PadMode::Constant,
                [(0.1444129, 0.4340018), (0.1719399, 0.2320596)],
            ),
            (PadMode::Reflect, [(-0.1111741, 0.0), (0.3216796, 0.36608)]),
            (
                PadMode::Edge,
                [(0.3444129, 0.9168445), (0.5935454, -0.1072223)],
            ),
        ];
        let client = test_client();
        let signals = DeviceTensor::from_slice(&client, &noise(20, 0), [1, 20]);
        let window = hann_window::<f32>(&client, 8);
        for (pad_mode, expected) in cases {
            let config = StftConfig {
                n_fft: 8,
                hop_length: 4,
                pad_mode,
                ..Default::default()
            };
            let out = stft(&signals, &window, &config);
            assert_eq!(out.real.shape(), &[1, 5, 6]);
            let (real, imag) = (out.real.to_vec(), out.imag.to_vec());
            for (frame, (re, im)) in [0, 5].into_iter().zip(expected) {
                let actual = [real[6 + frame], imag[6 + frame]];
                assert_close(&actual, &[re, im], 1e-5);
            }
        }
    }

    fn stft_of_samples(samples: &[f32], pad_mode: PadMode) -> StftOutput<f32> {
        let client = test_client();
        let config = StftConfig {
            n_fft: 8,
            hop_length: 4,
            pad_mode,
            ..Default::default()
        };
        let signals = DeviceTensor::from_slice(&client, samples, [1, samples.len()]);
        stft(&signals, &hann_window::<f32>(&client, 8), &config)
    }

    #[test]
    fn test_short_signal() {
        let client = test_client();
        let window = hann_window::<f32>(&client, 8).to_vec();
        let cases = [
            (PadMode::Constant, [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0]),
            (PadMode::Edge, [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0]),
        ];
        for (pad_mode, padded) in cases {
            let out = stft_of_samples(&[1.0, 2.0, 3.0], pad_mode);
            assert_eq!(out.real.shape(), &[1, 5, 1]);
            let (real, imag, _) = reference_stft(&padded, &window, 8, 4, false, true);
            assert_close(&out.real.to_vec(), &real, 1e-5);
            assert_close(&out.imag.to_vec(), &imag, 1e-5);
        }
    }

    #[test]
    #[should_panic(expected = "signal too short for reflect padding")]
    fn test_short_signal_reflect_panics() {
        stft_of_samples(&[1.0, 2.0, 3.0], PadMode::Reflect);
    }

    #[test]
    #[should_panic(expected = "device::stft: signals must not be empty")]
    fn test_empty_signal_panics() {
        stft_of_samples(&[], PadMode::Constant);
    }
}
