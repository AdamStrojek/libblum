use cubecl::prelude::*;

use crate::{
    config::{MelConfig, MelNorm},
    convert::MelFormula,
    util::cube_count_and_dim_1d,
};

#[cube(launch_unchecked)]
fn fft_frequencies_kernel<F: Float>(output: &mut [F], sample_rate: f32, #[comptime] n_fft: usize) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    output[ABSOLUTE_POS] =
        F::cast_from(ABSOLUTE_POS) * F::cast_from(sample_rate) / F::cast_from(n_fft);
}

pub fn fft_frequencies<F: Float + CubeElement>(
    client: &Client,
    sample_rate: F,
    n_fft: u32,
) -> Vec<F> {
    assert!(n_fft > 0, "fft_frequencies: n_fft must be > 0");
    let len = (1 + n_fft / 2) as usize;
    let output_handle = client.empty(len * core::mem::size_of::<F>());

    let (count, dim) = cube_count_and_dim_1d(len);

    unsafe {
        fft_frequencies_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(output_handle.clone(), len),
            sample_rate.to_f32().expect("sample_rate must fit in f32"),
            n_fft as usize,
        )
    };

    let output_raw = client.read_one_unchecked(output_handle);
    F::from_bytes(&output_raw).to_vec()
}

/// Mel filterbank without normalization (triangles peak at 1), read back to the host.
///
/// Returns `(weights, [n_mels, 1 + n_fft / 2])`. See [`crate::device::mel_filterbank`] for the
/// device version with Slaney normalization.
pub fn mel<F: Float + CubeElement>(
    client: &Client,
    sample_rate: F,
    n_fft: u32,
    n_mels: u32, // = 128,
    fmin: F,     // = 0.0,
    fmax: Option<F>,
    formula: MelFormula,
) -> (Vec<F>, Vec<usize>) {
    let to_f32 = |x: F| x.to_f32().expect("mel: parameters must fit in f32");
    let config = MelConfig {
        sample_rate: to_f32(sample_rate),
        n_mels: n_mels as usize,
        fmin: to_f32(fmin),
        fmax: fmax.map(to_f32),
        formula,
        norm: MelNorm::None,
    };
    let weights = crate::device::mel_filterbank::<F>(client, n_fft as usize, &config);
    let shape = weights.shape().to_vec();
    (weights.to_vec(), shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::mel_frequencies;
    use crate::test_utils::test_client;

    #[test]
    fn test_fft_frequencies_even() {
        let sr = 22000.0;
        let n_fft = 10;
        let result = fft_frequencies::<f32>(&test_client(), sr, n_fft);
        let expected = [0.0, 2200.0, 4400.0, 6600.0, 8800.0, 11000.0];
        assert_eq!(result.len(), expected.len());
        assert_eq!(&result, &expected);
    }

    #[test]
    fn test_fft_frequencies_odd() {
        let sr = 22000.0;
        let n_fft = 11;
        let result = fft_frequencies::<f32>(&test_client(), sr, n_fft);
        let expected = [0.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0];
        assert_eq!(result.len(), expected.len());
        assert_eq!(&result, &expected);
    }

    #[test]
    fn test_mel() {
        let client = test_client();
        let (weights, shape) = mel::<f32>(
            &client,
            16_000.0,
            400,
            80,
            0.0,
            Some(8_000.0),
            MelFormula::default(),
        );
        assert_eq!(shape, vec![80, 201]);
        assert!(
            weights.iter().all(|w| (0.0..=1.0).contains(w)),
            "weights outside [0, 1]"
        );

        // Adjacent triangles overlap so that, between the first and last filter centre,
        // the weights of every FFT bin sum to one.
        let mel_f = mel_frequencies::<f32>(&client, 82, 0.0, 8_000.0, MelFormula::Slaney);
        let freqs = fft_frequencies::<f32>(&client, 16_000.0, 400);
        let mut checked = 0;
        for (k, &freq) in freqs.iter().enumerate() {
            if freq < mel_f[1] || freq > mel_f[80] {
                continue;
            }
            let column_sum: f32 = (0..80).map(|m| weights[m * 201 + k]).sum();
            assert!(
                (column_sum - 1.0).abs() < 1e-4,
                "bin {k} ({freq} Hz): weights sum to {column_sum}"
            );
            checked += 1;
        }
        assert!(checked > 150, "only {checked} bins checked");
    }

    #[test]
    fn test_fft_frequencies_large() {
        let result = fft_frequencies::<f32>(&test_client(), 16_000.0, 4096);
        assert_eq!(result.len(), 2049);
        assert_eq!(result[2048], 8000.0);
        assert!((result[1] - 3.90625).abs() < 1e-5);
    }

    #[test]
    #[should_panic(expected = "fft_frequencies: n_fft must be > 0")]
    fn test_fft_frequencies_zero_n_fft_panics() {
        fft_frequencies::<f32>(&test_client(), 16_000.0, 0);
    }
}
