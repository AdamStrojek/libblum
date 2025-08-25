use std::{default, f32};

use cubecl::prelude::*;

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
    input: Array<F>,
    output: &mut Array<F>,
    #[comptime] formula: MelFormula,
) {
    match formula {
        MelFormula::Slaney => {
            let min_log_hz = F::new(MIN_LOG_HZ); // beginning of log region (Hz)
            output[ABSOLUTE_POS] = if input[ABSOLUTE_POS] < min_log_hz {
                // linear part
                (input[ABSOLUTE_POS] - F::new(F_MIN)) / F::new(F_SP)
            } else {
                // log-scale part
                F::new(MIN_LOG_MEL) + F::log(input[ABSOLUTE_POS] / min_log_hz) / F::new(LOG_STEP)
            };
        }
        MelFormula::HTK => {
            output[ABSOLUTE_POS] = F::new(2595.0)
                * F::log(F::new(1.0) + input[ABSOLUTE_POS] / F::new(700.0))
                / F::new(f32::consts::LN_10);
        }
    };
}

pub fn hz_to_mel<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    input: &[F],
    formula: MelFormula,
) -> Vec<F> {
    let client = R::client(device);

    let input_handle = client.create(F::as_bytes(input));
    let output_handle = client.empty(core::mem::size_of_val(input));

    unsafe {
        hz_to_mel_kernel::launch_unchecked::<F, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(input.len() as u32),
            ArrayArg::from_raw_parts::<F>(&input_handle, input.len(), 1),
            ArrayArg::from_raw_parts::<F>(&output_handle, input.len(), 1),
            formula,
        );
    }

    let raw_output = client.read_one(output_handle);
    F::from_bytes(&raw_output).to_vec()
}

#[cube(launch_unchecked)]
fn mel_to_hz_kernel<F: Float>(
    input: Array<F>,
    output: &mut Array<F>,
    #[comptime] formula: MelFormula,
) {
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
                * F::powf(F::new(10.0), (input[ABSOLUTE_POS] / F::new(2595.0)))
                - F::new(1.0);
        }
    };
}

pub fn mel_to_hz<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    input: &[F],
    formula: MelFormula,
) -> Vec<F> {
    let client = R::client(device);

    let input_handle = client.create(F::as_bytes(input));
    let output_handle = client.empty(core::mem::size_of_val(input));

    unsafe {
        mel_to_hz_kernel::launch_unchecked::<F, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(input.len() as u32),
            ArrayArg::from_raw_parts::<F>(&input_handle, input.len(), 1),
            ArrayArg::from_raw_parts::<F>(&output_handle, input.len(), 1),
            formula,
        );
    }

    let raw_output = client.read_one(output_handle);
    F::from_bytes(&raw_output).to_vec()
}

pub fn mel_frequencies<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    n_mels: u32,
    fmin: F,
    fmax: F, // = 11025.0
    formula: MelFormula,
) -> Vec<F> {
    // TODO Support formula parameter, now using only Stanley
    let mut min_max_mel = hz_to_mel::<R, F>(device, &[fmin, fmax], formula);
    let [min_mel, max_mel] = min_max_mel[..] else {
        panic!()
    };

    // TODO Rewrite in kernel
    let step = (max_mel - min_mel) / Float::new(n_mels as f32 - 1.0);
    let mels = (0..n_mels)
        .map(|i| min_mel + step * F::new(i as f32))
        .collect::<Vec<F>>();

    mel_to_hz::<R, F>(device, &mels, formula)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hz_to_mel_0() {
        let result = hz_to_mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[0.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[0.0]);
    }

    #[test]
    fn test_hz_to_mel_100() {
        let result = hz_to_mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[100.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[1.5]);
    }

    #[test]
    fn test_hz_to_mel_8000() {
        let result = hz_to_mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[8_000.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[45.245644]);
    }

    #[test]
    fn test_hz_to_mel_0_8000() {
        let result = hz_to_mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[0.0, 8_000.0],
            MelFormula::Slaney,
        );

        assert_eq!(&result, &[0.0, 45.245644]);
    }

    #[test]
    fn test_mel_to_hz_0() {
        let result = mel_to_hz::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[0.0],
            MelFormula::Slaney,
        );
        assert_eq!(&result, &[0.0]);
    }

    #[test]
    fn test_mel_to_hz_1_5() {
        let result = mel_to_hz::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            &[1.5],
            MelFormula::Slaney,
        );
        assert_eq!(&result, &[100.0]);
    }

    #[test]
    fn test_mel_to_hz_45_245644() {
        let result = mel_to_hz::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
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
        let device = Default::default();

        let mels = hz_to_mel::<cubecl::wgpu::WgpuRuntime, _>(&device, freqs, MelFormula::Slaney);
        let freqs_hat =
            mel_to_hz::<cubecl::wgpu::WgpuRuntime, _>(&device, &mels, MelFormula::Slaney);

        freqs.iter().zip(freqs_hat.iter()).for_each(|(a, b)| {
            assert!((a - b).abs() < 1e-2, "a: {}, b: {}", a, b);
        });
    }
}
