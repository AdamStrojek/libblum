use std::{default, f32};

use cubecl::prelude::*;

use crate::util::cube_count_and_dim_1d;

#[derive_cube_comptime]
#[derive(Default)]
pub enum MelFormula {
    #[default]
    Slaney,
    /// Hidden Markov Model Toolkit
    #[allow(clippy::upper_case_acronyms)]
    HTK,
}

const F_MIN: f32 = 0.0;
const F_SP: f32 = 200.0 / 3.0;
const MIN_LOG_HZ: f32 = 1_000.0f32;
const MIN_LOG_MEL: f32 = (MIN_LOG_HZ - F_MIN) / F_SP;
// Precomputed ln(6.4) / 27.0
const LOG_STEP: f32 = 0.068751775;

#[cube(launch_unchecked)]
fn hz_to_mel_kernel<F: Float>(
    input: &[F],
    output: &mut [F],
    #[comptime] formula: MelFormula,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    match formula {
        MelFormula::Slaney => {
            let min_log_hz = F::new(MIN_LOG_HZ); // beginning of log region (Hz)
            output[ABSOLUTE_POS] = if input[ABSOLUTE_POS] < min_log_hz {
                // linear part
                (input[ABSOLUTE_POS] - F::new(F_MIN)) / F::new(F_SP)
            } else {
                // log-scale part
                F::new(MIN_LOG_MEL) + F::ln(input[ABSOLUTE_POS] / min_log_hz) / F::new(LOG_STEP)
            };
        }
        MelFormula::HTK => {
            output[ABSOLUTE_POS] = F::new(2595.0)
                * F::ln(F::new(1.0) + input[ABSOLUTE_POS] / F::new(700.0))
                / F::new(f32::consts::LN_10);
        }
    };
}

pub fn hz_to_mel<F: Float + CubeElement>(
    client: &Client,
    input: &[F],
    formula: MelFormula,
) -> Vec<F> {

    let input_handle = client.create_from_slice(F::as_bytes(input));
    if input.is_empty() {
        return Vec::new();
    }

    let output_handle = client.empty(core::mem::size_of_val(input));

    let (count, dim) = cube_count_and_dim_1d(input.len());
    unsafe {
        hz_to_mel_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
            formula,
        );
    }

    let raw_output = client.read_one_unchecked(output_handle);
    F::from_bytes(&raw_output).to_vec()
}

#[cube(launch_unchecked)]
fn mel_to_hz_kernel<F: Float>(
    input: &[F],
    output: &mut [F],
    #[comptime] formula: MelFormula,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    match formula {
        MelFormula::Slaney => {
            let min_log_mel = F::new(MIN_LOG_MEL); // same (Mels)
            output[ABSOLUTE_POS] = if input[ABSOLUTE_POS] < min_log_mel {
                // linear part
                F::new(F_MIN) + F::new(F_SP) * input[ABSOLUTE_POS]
            } else {
                // log-scale part
                // freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
                F::new(MIN_LOG_HZ) * F::exp(F::new(LOG_STEP) * (input[ABSOLUTE_POS] - min_log_mel))
            };
        }
        MelFormula::HTK => {
            output[ABSOLUTE_POS] = F::new(700.0)
                * (F::powf(F::new(10.0), input[ABSOLUTE_POS] / F::new(2595.0)) - F::new(1.0));
        }
    };
}

pub fn mel_to_hz<F: Float + CubeElement>(
    client: &Client,
    input: &[F],
    formula: MelFormula,
) -> Vec<F> {

    let input_handle = client.create_from_slice(F::as_bytes(input));
    if input.is_empty() {
        return Vec::new();
    }

    let output_handle = client.empty(core::mem::size_of_val(input));

    let (count, dim) = cube_count_and_dim_1d(input.len());
    unsafe {
        mel_to_hz_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
            formula,
        );
    }

    let raw_output = client.read_one_unchecked(output_handle);
    F::from_bytes(&raw_output).to_vec()
}

pub fn mel_frequencies<F: Float + CubeElement>(
    client: &Client,
    n_mels: u32,
    fmin: F,
    fmax: F, // = 11025.0
    formula: MelFormula,
) -> Vec<F> {
    assert!(n_mels >= 1, "mel_frequencies: n_mels must be >= 1");

    let mut min_max_mel = hz_to_mel::<F>(client, &[fmin, fmax], formula);
    let [min_mel, max_mel] = min_max_mel[..] else {
        panic!()
    };

    // TODO Rewrite in kernel
    let step = if n_mels > 1 {
        (max_mel - min_mel) / F::new(n_mels as f32 - 1.0)
    } else {
        F::new(0.0)
    };
    let mels = (0..n_mels)
        .map(|i| min_mel + step * F::new(i as f32))
        .collect::<Vec<F>>();

    mel_to_hz::<F>(client, &mels, formula)
}

#[cfg(test)]
mod tests {
    use crate::test_utils::{assert_close, test_client};
    use super::*;

    #[test]
    fn test_hz_to_mel_0() {
        let result = hz_to_mel::<f32>(
            &test_client(),
            &[0.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[0.0]);
    }

    #[test]
    fn test_hz_to_mel_100() {
        let result = hz_to_mel::<f32>(
            &test_client(),
            &[100.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[1.5]);
    }

    #[test]
    fn test_hz_to_mel_8000() {
        let result = hz_to_mel::<f32>(
            &test_client(),
            &[8_000.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[45.245644]);
    }

    #[test]
    fn test_hz_to_mel_0_8000() {
        let result = hz_to_mel::<f32>(
            &test_client(),
            &[0.0, 8_000.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[0.0, 45.245644]);
    }

    #[test]
    fn test_mel_to_hz_0() {
        let result = mel_to_hz::<f32>(
            &test_client(),
            &[0.0],
            MelFormula::Slaney,
        );
        assert_eq!(&result, &[0.0]);
    }

    #[test]
    fn test_mel_to_hz_1_5() {
        let result = mel_to_hz::<f32>(
            &test_client(),
            &[1.5],
            MelFormula::Slaney,
        );
        assert_eq!(&result, &[100.0]);
    }

    #[test]
    fn test_mel_to_hz_45_245644() {
        let result = mel_to_hz::<f32>(
            &test_client(),
            &[45.245644],
            MelFormula::Slaney,
        );
        // Due to precision, we expect a value close to 8000.0
        assert!(
            (result[0] - 8000.0).abs() < 1e-2,
            "a: {}, b: {}",
            result[0],
            8000.0
        );
    }

    #[test]
    fn test_hz_mel_hz_chain() {
        let freqs: &[f32] = &[0.0, 100.0, 1000.0, 8000.0, 16000.0];
        let client = test_client();

        let mels = hz_to_mel::<_>(&client, freqs, MelFormula::Slaney);
        let freqs_hat =
            mel_to_hz::<_>(&client, &mels, MelFormula::Slaney);

        freqs.iter().zip(freqs_hat.iter()).for_each(|(a, b)| {
            assert!((a - b).abs() < 1e-2, "a: {}, b: {}", a, b);
        });
    }

    #[test]
    fn test_hz_to_mel_large() {
        let freqs: Vec<f32> = (0..2000).map(|i| i as f32).collect();
        let result = hz_to_mel::<f32>(&test_client(), &freqs, MelFormula::Slaney);
        assert_eq!(result.len(), 2000);
        let expected: Vec<f32> = (0..1000).map(|i| i as f32 / (200.0 / 3.0)).collect();
        assert_close(&result[..1000], &expected, 1e-4);
    }

    #[test]
    fn test_hz_to_mel_empty() {
        let result = hz_to_mel::<f32>(&test_client(), &[], MelFormula::Slaney);
        assert!(result.is_empty());
    }

    #[test]
    fn test_hz_to_mel_htk_1000() {
        let result = hz_to_mel::<f32>(&test_client(), &[1000.0], MelFormula::HTK);
        assert_close(&result, &[999.9855], 1e-2);
    }

    #[test]
    fn test_mel_to_hz_htk_1000() {
        let result = mel_to_hz::<f32>(&test_client(), &[999.9855], MelFormula::HTK);
        assert_close(&result, &[1000.0], 1e-2);
    }

    #[test]
    fn test_hz_mel_hz_chain_htk() {
        let freqs: &[f32] = &[0.0, 100.0, 1000.0, 8000.0, 16000.0];
        let client = test_client();
        let mels = hz_to_mel::<f32>(&client, freqs, MelFormula::HTK);
        let freqs_hat = mel_to_hz::<f32>(&client, &mels, MelFormula::HTK);
        assert_close(&freqs_hat, freqs, 1e-1);
    }

    #[test]
    fn test_mel_frequencies_single() {
        let result = mel_frequencies::<f32>(&test_client(), 1, 100.0, 8000.0, MelFormula::Slaney);
        assert_close(&result, &[100.0], 1e-3);
    }

    #[test]
    fn test_mel_frequencies_endpoints() {
        let client = test_client();
        for formula in [MelFormula::Slaney, MelFormula::HTK] {
            let result = mel_frequencies::<f32>(&client, 10, 0.0, 8000.0, formula);
            assert_eq!(result.len(), 10);
            assert!(result[0].abs() < 1e-1, "first = {}", result[0]);
            assert!((result[9] - 8000.0).abs() < 1e-1, "last = {}", result[9]);
            assert!(result.windows(2).all(|w| w[0] < w[1]), "{result:?}");
        }
    }
}
