use cubecl::prelude::*;

use crate::{
    convert::{MelFormula, mel_frequencies},
    util::{cube_2d_count_and_dims, cube_count_and_dim_1d},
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

#[cube(launch_unchecked)]
fn mel_kernel<F: Float>(
    mel_f: &[F],
    fftfreqs: &[F],
    // fdiff: &[F],
    output: &mut Tensor<F>,
) {
    // for i in range(n_mels):
    //     # lower and upper slopes for all bins
    //     lower = -ramps[i] / fdiff[i]
    //     upper = ramps[i + 2] / fdiff[i + 1]

    //     # .. then intersect them with each other and zero
    //     weights[i] = np.maximum(0, np.minimum(lower, upper))
    if (ABSOLUTE_POS_X as usize) < output.shape(0) && (ABSOLUTE_POS_Y as usize) < output.shape(1) {
        let ramps = mel_f[ABSOLUTE_POS_X as usize] - fftfreqs[ABSOLUTE_POS_Y as usize];
        let ramps_plus2 = mel_f[(ABSOLUTE_POS_X as usize) + 2] - fftfreqs[ABSOLUTE_POS_Y as usize];

        let fdiff = mel_f[(ABSOLUTE_POS_X as usize) + 1] - mel_f[ABSOLUTE_POS_X as usize];
        let fdiff_plus1 =
            mel_f[(ABSOLUTE_POS_X as usize) + 2] - mel_f[(ABSOLUTE_POS_X as usize) + 1];

        let lower = -ramps / fdiff;
        let upper = ramps_plus2 / fdiff_plus1;
        let idx = output.stride(0) * (ABSOLUTE_POS_X as usize)
            + output.stride(1) * (ABSOLUTE_POS_Y as usize);
        output[idx] = F::max(F::new(0.0_f32), F::min(lower, upper));
    }
}

pub fn mel<F: Float + CubeElement>(
    client: &Client,
    sample_rate: F,
    n_fft: u32,
    n_mels: u32, // = 128,
    fmin: F,     // = 0.0,
    fmax: Option<F>,
    formula: MelFormula, // TODO: norm: Optional[Union[Literal["slaney"], float]] = "slaney",
) -> (Vec<F>, Vec<usize>) {
    // https://github.com/librosa/librosa/blob/main/librosa/filters.py#L128
    let fmax = fmax.unwrap_or_else(|| sample_rate / F::new(2.0_f32));

    // # Center freqs of each FFT bin
    let fftfreqs_len = (1 + n_fft / 2) as usize;
    let fftfreqs = client.empty(fftfreqs_len * core::mem::size_of::<F>());
    let (count, dim) = cube_count_and_dim_1d(fftfreqs_len);
    unsafe {
        fft_frequencies_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(fftfreqs.clone(), fftfreqs_len),
            sample_rate.to_f32().expect("sample_rate must fit in f32"),
            n_fft as usize,
        )
    };

    // 'Center freqs' of mel bands - uniformly spaced between limits
    let mel_f_len = n_mels + 2;
    let mel_f = mel_frequencies::<F>(client, mel_f_len, fmin, fmax, formula);
    // TODO: Rewrite it to use handle, so we will not unpack from GPU memory
    let mel_f = client.create_from_slice(F::as_bytes(&mel_f));

    let (count, dim) = cube_2d_count_and_dims(n_mels, fftfreqs_len as u32);

    let weights_shape = vec![n_mels as usize, fftfreqs_len];
    let weights_len = n_mels as usize * fftfreqs_len;
    let weights = client.empty(weights_len * core::mem::size_of::<F>());
    unsafe {
        mel_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(mel_f.clone(), mel_f_len as usize),
            BufferArg::from_raw_parts(fftfreqs.clone(), fftfreqs_len),
            TensorArg::from_raw_parts(
                weights.clone(),
                vec![fftfreqs_len, 1].into(),
                weights_shape.clone().into(),
            ),
        );
    }
    let raw_result = client.read_one_unchecked(weights);

    // TODO: Add optional normalization

    (F::from_bytes(&raw_result).to_vec(), weights_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn test_mel_kernel_stays_in_bounds() {
        // n_mels = 10 is not a multiple of the 16-wide cube, so the grid has extra threads.
        // The weights buffer is followed by two sentinel rows that the kernel must not touch.
        let client = test_client();
        let (n_mels, n_freqs) = (10usize, 21usize);
        let mel_f =
            mel_frequencies::<f32>(&client, n_mels as u32 + 2, 0.0, 8_000.0, MelFormula::Slaney);
        let freqs = fft_frequencies::<f32>(&client, 16_000.0, 40);
        let sentinel = -7.0f32;
        let buffer = vec![sentinel; (n_mels + 2) * n_freqs];

        let mel_f = client.create_from_slice(f32::as_bytes(&mel_f));
        let freqs = client.create_from_slice(f32::as_bytes(&freqs));
        let weights = client.create_from_slice(f32::as_bytes(&buffer));
        let (count, dim) = cube_2d_count_and_dims(n_mels as u32, n_freqs as u32);
        unsafe {
            mel_kernel::launch_unchecked::<f32>(
                &client,
                count,
                dim,
                BufferArg::from_raw_parts(mel_f, n_mels + 2),
                BufferArg::from_raw_parts(freqs, n_freqs),
                TensorArg::from_raw_parts(
                    weights.clone(),
                    vec![n_freqs, 1].into(),
                    vec![n_mels, n_freqs].into(),
                ),
            );
        }
        let result = f32::from_bytes(&client.read_one_unchecked(weights)).to_vec();
        let tail = &result[n_mels * n_freqs..];
        assert!(
            tail.iter().all(|&w| w == sentinel),
            "kernel wrote past the weights buffer: {tail:?}"
        );
    }
}
