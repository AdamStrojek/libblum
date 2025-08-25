use cubecl::{prelude::*, std::tensor::TensorHandle};

use crate::{
    convert::{MelFormula, mel_frequencies},
    ops::{diff, diff_kernel, subtract_outer, subtract_outer_kernel},
    util::cube_2d_count_and_dims,
};

#[cube(launch_unchecked)]
fn fft_frequencies_kernel<F: Float>(output: &mut Array<F>, sample_rate: F, #[comptime] n_fft: u32) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    output[ABSOLUTE_POS] = F::cast_from(ABSOLUTE_POS) * sample_rate / F::cast_from(n_fft);
}

pub fn fft_frequencies<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    sample_rate: F,
    n_fft: u32,
) -> Vec<F> {
    let client = R::client(device);
    let line_size = 1;
    let len = (1 + n_fft / 2) as usize;
    let output_handle = client.empty(len * core::mem::size_of::<F>());

    unsafe {
        fft_frequencies_kernel::launch_unchecked::<F, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(len as u32),
            ArrayArg::from_raw_parts::<F>(&output_handle, len, line_size),
            ScalarArg::new(sample_rate),
            n_fft,
        )
    };

    let output_raw = client.read_one(output_handle);
    F::from_bytes(&output_raw).to_vec()
}

#[cube(launch_unchecked)]
fn mel_kernel<F: Float>(
    mel_f: Array<F>,
    fftfreqs: Array<F>,
    // fdiff: Array<F>,
    output: &mut Tensor<F>,
) {
    // for i in range(n_mels):
    //     # lower and upper slopes for all bins
    //     lower = -ramps[i] / fdiff[i]
    //     upper = ramps[i + 2] / fdiff[i + 1]

    //     # .. then intersect them with each other and zero
    //     weights[i] = np.maximum(0, np.minimum(lower, upper))
    if ABSOLUTE_POS_X < mel_f.len() && ABSOLUTE_POS_Y < fftfreqs.len() {
        let ramps = mel_f[ABSOLUTE_POS_X] - fftfreqs[ABSOLUTE_POS_Y];
        let ramps_plus2 = mel_f[ABSOLUTE_POS_X + 2] - fftfreqs[ABSOLUTE_POS_Y];

        let fdiff = mel_f[ABSOLUTE_POS_X + 1] - mel_f[ABSOLUTE_POS_X];
        let fdiff_plus1 = mel_f[ABSOLUTE_POS_X + 2] - mel_f[ABSOLUTE_POS_X + 1];

        let lower = -ramps / fdiff;
        let upper = ramps_plus2 / fdiff_plus1;
        output[output.stride(0) * ABSOLUTE_POS_X + output.stride(1) * ABSOLUTE_POS_Y] =
            F::max(F::new(0.0), F::min(lower, upper));
    }
}

pub fn mel<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    sample_rate: F,
    n_fft: u32,
    n_mels: u32, // = 128,
    fmin: F,     // = 0.0,
    fmax: Option<F>,
    formula: MelFormula, // TODO: norm: Optional[Union[Literal["slaney"], float]] = "slaney",
) -> (Vec<F>, Vec<usize>) {
    // https://github.com/librosa/librosa/blob/main/librosa/filters.py#L128
    let fmax = fmax.unwrap_or_else(|| sample_rate / F::new(2.0));

    let client = R::client(device);
    let line_size = 1;

    // # Center freqs of each FFT bin
    let fftfreqs_len = (1 + n_fft / 2) as usize;
    let fftfreqs = client.empty(fftfreqs_len * core::mem::size_of::<F>());
    unsafe {
        fft_frequencies_kernel::launch_unchecked::<F, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(fftfreqs_len as u32),
            ArrayArg::from_raw_parts::<F>(&fftfreqs, fftfreqs_len, line_size),
            ScalarArg::new(sample_rate),
            n_fft,
        )
    };

    // 'Center freqs' of mel bands - uniformly spaced between limits
    let mel_f_len = n_mels + 2;
    let mel_f = mel_frequencies::<R, F>(device, mel_f_len, fmin, fmax, formula);
    // TODO: Rewrite it to use handle, so we will not unpack from GPU memory
    let mel_f = client.create(F::as_bytes(&mel_f));

    let (count, dim) = cube_2d_count_and_dims::<R>(&client, 16u32, n_mels, fftfreqs_len as u32);

    let weights_shape = vec![n_mels as usize, fftfreqs_len];
    let weights = TensorHandle::<R, F>::empty(&client, weights_shape.clone());
    unsafe {
        mel_kernel::launch_unchecked::<F, R>(
            &client,
            count,
            dim,
            ArrayArg::from_raw_parts::<F>(&mel_f, mel_f_len as usize, line_size),
            ArrayArg::from_raw_parts::<F>(&fftfreqs, fftfreqs_len, line_size),
            weights.as_arg(line_size),
        );
    }
    let raw_result = client.read_one_tensor(weights.handle.copy_descriptor(
        &weights.shape,
        &weights.strides,
        core::mem::size_of::<F>(),
    ));

    // TODO: Add optional normalization

    (F::from_bytes(&raw_result).to_vec(), weights_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft_frequencies_even() {
        let sr = 22000.0;
        let n_fft = 10;
        let result =
            fft_frequencies::<cubecl::wgpu::WgpuRuntime, f32>(&Default::default(), sr, n_fft);
        let expected = [0.0, 2200.0, 4400.0, 6600.0, 8800.0, 11000.0];
        assert_eq!(result.len(), expected.len());
        assert_eq!(&result, &expected);
    }

    #[test]
    fn test_fft_frequencies_odd() {
        let sr = 22000.0;
        let n_fft = 11;
        let result =
            fft_frequencies::<cubecl::wgpu::WgpuRuntime, f32>(&Default::default(), sr, n_fft);
        let expected = [0.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0];
        assert_eq!(result.len(), expected.len());
        assert_eq!(&result, &expected);
    }

    // #[test]
    fn test_mel_small() {
        let result = mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            16_000.0,
            40,
            43,
            0.0,
            Some(8_000.0),
            MelFormula::default(),
        );

        println!("mel {result:?}");
    }

    #[test]
    fn test_mel() {
        let (weights, shape) = mel::<cubecl::wgpu::WgpuRuntime, f32>(
            &Default::default(),
            16_000.0,
            400,
            80,
            0.0,
            Some(8_000.0),
            MelFormula::default(),
        );

        println!("weights:");
        for line in weights.chunks(shape[1]) {
            println!("{line:?}");
        }
        println!("Shape: {shape:?}");
    }
}
