use cubecl::prelude::*;

use super::DeviceTensor;
use crate::{
    convert::{MelFormula, hz_to_mel_scalar, mel_to_hz_scalar},
    util::cube_count_and_dim_1d,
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
}
