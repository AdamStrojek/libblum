use cubecl::prelude::*;

use super::DeviceTensor;
use crate::{
    config::{MelConfig, MelNorm},
    convert::{MelFormula, hz_to_mel_scalar, mel_to_hz_scalar},
    util::{cube_2d_count_and_dims, cube_count_and_dim_1d},
};

#[cube(launch_unchecked)]
fn mel_frequencies_kernel<F: Float>(
    output: &mut [F],
    fmin: f32,
    fmax: f32,
    #[comptime] formula: MelFormula,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    let min_mel = hz_to_mel_scalar::<F>(F::cast_from(fmin), formula);
    let max_mel = hz_to_mel_scalar::<F>(F::cast_from(fmax), formula);
    let n = output.len();
    let mut step = F::new(0.0_f32);
    if n > 1 {
        step = (max_mel - min_mel) / F::cast_from(n - 1);
    }
    let mel = min_mel + step * F::cast_from(ABSOLUTE_POS);
    output[ABSOLUTE_POS] = mel_to_hz_scalar::<F>(mel, formula);
}

/// `n_mels` frequencies in Hz, evenly spaced on the mel scale between `fmin` and `fmax`
/// (like `librosa.mel_frequencies`), shape `[n_mels]`.
pub fn mel_frequencies<F: Float + CubeElement>(
    client: &Client,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
    formula: MelFormula,
) -> DeviceTensor<F> {
    assert!(n_mels >= 1, "device::mel_frequencies: n_mels must be >= 1");
    let output = DeviceTensor::<F>::empty(client, [n_mels]);

    let (count, dim) = cube_count_and_dim_1d(n_mels);
    unsafe {
        mel_frequencies_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            output.buffer_arg(),
            fmin,
            fmax,
            formula,
        );
    }
    output
}

#[cube(launch_unchecked)]
fn mel_filterbank_kernel<F: Float>(
    mel_f: &[F],
    output: &mut Tensor<F>,
    sample_rate: f32,
    n_fft: u32,
    #[comptime] slaney_norm: bool,
) {
    let i = ABSOLUTE_POS_X as usize;
    let k = ABSOLUTE_POS_Y as usize;
    if i >= output.shape(0) || k >= output.shape(1) {
        terminate!();
    }

    // Centre frequency of FFT bin k.
    let freq = F::cast_from(k) * F::cast_from(sample_rate) / F::cast_from(n_fft);
    let (left, centre, right) = (mel_f[i], mel_f[i + 1], mel_f[i + 2]);
    let lower = (freq - left) / (centre - left);
    let upper = (right - freq) / (right - centre);
    let mut weight = F::max(F::new(0.0_f32), F::min(lower, upper));
    if slaney_norm {
        // Divide each triangle by its width in Hz (librosa `norm="slaney"`).
        weight *= F::new(2.0_f32) / (right - left);
    }

    let idx = i * output.stride(0) + k * output.stride(1);
    output[idx] = weight;
}

/// Mel filterbank matrix `[n_mels, 1 + n_fft / 2]` (like `librosa.filters.mel`).
pub fn mel_filterbank<F: Float + CubeElement>(
    client: &Client,
    n_fft: usize,
    config: &MelConfig,
) -> DeviceTensor<F> {
    assert!(n_fft > 0, "device::mel_filterbank: n_fft must be > 0");
    assert!(
        config.n_mels >= 1,
        "device::mel_filterbank: n_mels must be >= 1"
    );
    let fmax = config.fmax.unwrap_or(config.sample_rate / 2.0);
    let n_freqs = n_fft / 2 + 1;

    // Band edges: n_mels triangles need n_mels + 2 points.
    let mel_f = mel_frequencies::<F>(client, config.n_mels + 2, config.fmin, fmax, config.formula);
    let output = DeviceTensor::<F>::empty(client, [config.n_mels, n_freqs]);

    let (count, dim) = cube_2d_count_and_dims(config.n_mels as u32, n_freqs as u32);
    unsafe {
        mel_filterbank_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            mel_f.buffer_arg(),
            output.tensor_arg(),
            config.sample_rate,
            n_fft as u32,
            config.norm == MelNorm::Slaney,
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, reference_mel_frequencies, test_client};

    #[test]
    fn test_device_mel_frequencies_match_reference() {
        let client = test_client();
        for formula in [MelFormula::Slaney, MelFormula::HTK] {
            for (fmin, fmax) in [(0.0f32, 8_000.0f32), (300.0, 11_025.0)] {
                for n_mels in [1usize, 10, 130] {
                    let device = mel_frequencies::<f32>(&client, n_mels, fmin, fmax, formula);
                    assert_eq!(device.shape(), &[n_mels]);
                    let expected =
                        reference_mel_frequencies(n_mels, fmin, fmax, formula == MelFormula::HTK);
                    assert_close(&device.to_vec(), &expected, 1e-1);
                }
            }
        }
    }

    fn cpu_triangles(mel_f: &[f32], sr: f32, n_fft: usize) -> Vec<f32> {
        let n_mels = mel_f.len() - 2;
        let n_freqs = n_fft / 2 + 1;
        let mut out = vec![0.0f32; n_mels * n_freqs];
        for i in 0..n_mels {
            for k in 0..n_freqs {
                let x = k as f32 * sr / n_fft as f32;
                let lower = (x - mel_f[i]) / (mel_f[i + 1] - mel_f[i]);
                let upper = (mel_f[i + 2] - x) / (mel_f[i + 2] - mel_f[i + 1]);
                out[i * n_freqs + k] = lower.min(upper).max(0.0);
            }
        }
        out
    }

    fn config(n_mels: usize, norm: MelNorm) -> MelConfig {
        MelConfig {
            sample_rate: 16_000.0,
            n_mels,
            norm,
            ..Default::default()
        }
    }

    #[test]
    fn test_filterbank_none_matches_cpu() {
        let client = test_client();
        for n_mels in [80usize, 10] {
            let fb = mel_filterbank::<f32>(&client, 400, &config(n_mels, MelNorm::None));
            assert_eq!(fb.shape(), &[n_mels, 201]);
            let mel_f =
                mel_frequencies::<f32>(&client, n_mels + 2, 0.0, 8_000.0, MelFormula::Slaney)
                    .to_vec();
            assert_close(&fb.to_vec(), &cpu_triangles(&mel_f, 16_000.0, 400), 1e-5);
        }
    }

    #[test]
    fn test_filterbank_slaney_scales_rows() {
        let client = test_client();
        let n_mels = 40;
        let plain = mel_filterbank::<f32>(&client, 512, &config(n_mels, MelNorm::None)).to_vec();
        let slaney = mel_filterbank::<f32>(&client, 512, &config(n_mels, MelNorm::Slaney)).to_vec();
        let mel_f =
            mel_frequencies::<f32>(&client, n_mels + 2, 0.0, 8_000.0, MelFormula::Slaney).to_vec();
        let n_freqs = 257;
        for i in 0..n_mels {
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            for k in 0..n_freqs {
                let expected = plain[i * n_freqs + k] * enorm;
                let actual = slaney[i * n_freqs + k];
                assert!(
                    (actual - expected).abs() <= 1e-5 * expected.abs().max(1e-3),
                    "row {i}, bin {k}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn test_filterbank_default_config_shape() {
        let client = test_client();
        let fb = mel_filterbank::<f32>(&client, 2048, &MelConfig::default());
        assert_eq!(fb.shape(), &[128, 1025]);
        let data = fb.to_vec();
        for (i, row) in data.chunks(1025).enumerate() {
            assert!(row.iter().any(|&w| w > 0.0), "filter {i} is empty");
        }
    }

    #[test]
    fn test_filterbank_kernel_stays_in_bounds() {
        // n_mels = 10 is not a multiple of the 16-wide cube, so the grid has extra threads.
        // The weights buffer is followed by two sentinel rows that the kernel must not touch.
        let client = test_client();
        let (n_mels, n_freqs, n_fft) = (10usize, 21usize, 40u32);
        let mel_f = mel_frequencies::<f32>(&client, n_mels + 2, 0.0, 8_000.0, MelFormula::Slaney);
        let sentinel = -7.0f32;
        let buffer = DeviceTensor::from_slice(
            &client,
            &vec![sentinel; (n_mels + 2) * n_freqs],
            [n_mels + 2, n_freqs],
        );
        let (client_, handle, _) = buffer.clone().into_parts();
        let weights = DeviceTensor::<f32>::from_parts(client_, handle, vec![n_mels, n_freqs]);
        let (count, dim) = cube_2d_count_and_dims(n_mels as u32, n_freqs as u32);
        unsafe {
            mel_filterbank_kernel::launch_unchecked::<f32>(
                &client,
                count,
                dim,
                mel_f.buffer_arg(),
                weights.tensor_arg(),
                16_000.0,
                n_fft,
                false,
            );
        }
        let tail = buffer.to_vec()[n_mels * n_freqs..].to_vec();
        assert!(
            tail.iter().all(|&w| w == sentinel),
            "kernel wrote past the weights buffer: {tail:?}"
        );
    }
}
