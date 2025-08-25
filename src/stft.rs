use std::{num, ops::Div, vec};

use cubecl::{
    prelude::*,
    server::{Allocation, AllocationDescriptor},
    std::tensor::TensorHandle,
    tune::AsFunctionTunableResult,
};

use crate::functional::pad_reflect;

#[cube(launch_unchecked)]
fn stft_kernel<F: Float>(
    input: Array<F>,
    window: Array<F>,
    output_real: &mut Tensor<F>,
    output_imag: &mut Tensor<F>,
    #[comptime] n_fft: u32,
    #[comptime] hop_length: u32,
) {
    // TODO: Originally PyTorch accept Tensor here where dim=[n_batch, wav] for batch processing
    // currently I don't need to process multiple signals or one signal split into multiple batches
    // PyTorch accepts window_size or window itself, to not complicate interface window need to
    // be generated outside of this function and provided as array, this allows you to choose
    // what window function you will use and also will allow you to cache window content for
    // later use
    let win_len = n_fft;

    let m = ABSOLUTE_POS_Y;
    let seg_start = m * hop_length;

    // Prepare segment
    let mut segment = Array::<F>::new(win_len);
    for i in 0..win_len {
        segment[i] = input[seg_start + i] * window[i];
    }

    // Calculate FFT
    // Precompute the angle increment
    let angle_increment = F::new(-2.0 * std::f32::consts::PI) / F::cast_from(n_fft);

    let ω = ABSOLUTE_POS_X;
    let mut real = F::new(0.0);
    let mut imag = F::new(0.0);

    #[unroll(true)]
    for k in 0..win_len {
        let angle = angle_increment * F::cast_from(k) * F::cast_from(ω);
        real += segment[k] * F::cos(angle);
        imag += segment[k] * F::sin(angle);
    }

    output_real[m * output_real.stride(1) + ω * output_real.stride(0)] = real;
    output_imag[m * output_imag.stride(1) + ω * output_imag.stride(0)] = imag;
}

pub fn stft<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    input: &[F],
    window: &[F],
    n_fft: usize,
    hop_length: usize,
    centered: bool,  // In PyTorch by default true
    one_sided: bool, // In PyTorch default to true
) -> (Vec<F>, Vec<F>, Vec<usize>) {
    // # Prepare data
    // Currently we support only window length equals to n_fft
    // Later we can pad window with zeros to match n_fft
    assert_eq!(window.len(), n_fft);

    let mut input_singal = vec![];
    if centered {
        // Fix input and apply pad with reflection
        // TODO: Allow to configure behavior of padding
        let pad = n_fft / 2;
        input_singal.extend(input[1..=pad].iter().rev());
        input_singal.extend_from_slice(input);
        input_singal.extend(input[input.len() - pad - 1..input.len() - 1].iter().rev());
    }

    let input_size = input_singal.len();

    // # Configure CubeCL
    let client = R::client(device);

    let line_size = 1;
    let elem_size = core::mem::size_of::<F>();
    // ## Inputs
    let input_handle = client.create(F::as_bytes(&input_singal));
    let window_handle = client.create(F::as_bytes(window));

    // ## Outputs
    // Shape:
    // From PyTensor: https://docs.pytorch.org/docs/stable/generated/torch.stft.html
    // N is the number of frequency samples, (n_fft // 2) + 1 for onesided=True, or otherwise n_fft.
    // T is the number of frames, 1 + L // hop_length for center=True,
    // or 1 + (L - n_fft) // hop_length otherwise.
    let n_freqs = if one_sided { 1 + n_fft / 2 } else { n_fft };
    let n_frames = 1 + (input_size - n_fft) / hop_length;

    let shape = vec![n_freqs, n_frames];
    let output_real = TensorHandle::<R, F>::empty(&client, shape.clone());
    let output_imag = TensorHandle::<R, F>::empty(&client, shape.clone());

    unsafe {
        stft_kernel::launch_unchecked::<F, R>(
            &client,
            // TODO: For biger tensors need to recalculate cube count and dim
            CubeCount::Static(1, 1, 1),
            CubeDim::new_2d(n_freqs as u32, n_frames as u32),
            ArrayArg::from_raw_parts::<F>(&input_handle, input_size, line_size),
            ArrayArg::from_raw_parts::<F>(&window_handle, window.len(), line_size),
            output_real.as_arg(line_size),
            output_imag.as_arg(line_size),
            n_fft as u32,
            hop_length as u32,
        );
    }

    let real_raw_result = client.read_one_tensor(output_real.handle.copy_descriptor(
        &output_real.shape,
        &output_real.strides,
        elem_size,
    ));
    let real_result = F::from_bytes(&real_raw_result).to_vec();

    let imag_raw_result = client.read_one_tensor(output_imag.handle.copy_descriptor(
        &output_imag.shape,
        &output_imag.strides,
        elem_size,
    ));
    let imag_result = F::from_bytes(&imag_raw_result).to_vec();

    (real_result, imag_result, shape)
}

#[cfg(test)]
mod test {
    use crate::{stft::*, window::hann_window};

    fn assert_eq_float_vec(a: &[f32], b: &[f32], epsilon: f32) {
        assert_eq!(a.len(), b.len(), "Vectors have different lengths");
        for (a_val, b_val) in a.iter().zip(b.iter()) {
            assert!(
                (a_val - b_val).abs() <= epsilon,
                "assertion failed: `(left == right)`\n  left: `{a_val}`, right: `{b_val}`"
            );
        }
    }

    #[test]
    fn test_sftf() {
        let device = Default::default();

        let input: Vec<f32> = (0..80).map(|x| x as f32).collect();
        let window: Vec<f32> = hann_window::<cubecl::wgpu::WgpuRuntime, f32>(&device, 40);

        let (real_result, imag_result, shape) =
            stft::<cubecl::wgpu::WgpuRuntime, f32>(&device, &input, &window, 40, 16, true, true);

        let expected_real: [f32; _] = [
            118.7762, 320.2438, 640.0000, 959.9999, 1279.3949, 1460.2238, -18.7762, -159.7733,
            -320.0000, -480.0001, -640.5371, -770.2239, -45.1993, 0.1784, 0.0000, -0.0000, -0.3528,
            44.1993, 9.1749, 0.1075, 0.0001, 0.0001, -0.1051, -8.1747, -6.2945, 0.0265, 0.0000,
            0.0001, 0.1368, 5.2946, 3.4142, -0.0510, -0.0001, -0.0002, 0.3100, -2.4145, -2.6228,
            -0.1121, 0.0001, 0.0002, 0.3785, 1.6231, 1.8315, -0.1484, -0.0000, -0.0000, 0.3383,
            -0.8315, -1.5085, -0.1560, -0.0001, -0.0002, 0.2207, 0.5083, 1.1854, -0.1368, -0.0000,
            -0.0000, 0.0764, -0.1854, -1.0251, -0.0979, -0.0001, -0.0001, -0.0443, 0.0249, 0.8647,
            -0.0495, -0.0001, -0.0001, -0.1063, 0.1352, -0.7762, -0.0024, -0.0000, -0.0000,
            -0.1014, -0.2238, 0.6878, 0.0334, 0.0001, 0.0001, -0.0475, 0.3124, -0.6368, 0.0516,
            -0.0001, -0.0002, 0.0212, -0.3636, 0.5858, 0.0509, -0.0000, 0.0000, 0.0717, 0.4143,
            -0.5573, 0.0340, -0.0000, -0.0001, 0.0815, -0.4429, 0.5288, 0.0076, 0.0000, 0.0001,
            0.0508, 0.4714, -0.5160, -0.0200, -0.0000, -0.0000, -0.0029, -0.4842, 0.5031, -0.0405,
            0.0000, -0.0000, -0.0513, 0.4968, -0.5031, -0.0480, 0.0000, 0.0000, -0.0706, -0.4969,
        ];

        let expected_imag: [f32; _] = [
            -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, 95.4078, 95.4933,
            95.4933, 95.2290, -12.7062, 0.0000, -21.3771, -21.2200, -21.2200, -21.6796, 8.4357,
            -0.0000, -5.5078, -5.3042, -5.3043, -5.8424, -4.1654, 0.0000, -2.3392, -2.1207,
            -2.1206, -2.6088, 3.2898, -0.0000, -1.2604, -1.0593, -1.0593, -1.3951, -2.4142,
            -0.0000, -0.7609, -0.6042, -0.6043, -0.7389, 2.0230, -0.0000, -0.4715, -0.3764,
            -0.3764, -0.3233, -1.6317, 0.0000, -0.2783, -0.2497, -0.2497, -0.0730, 1.4014, -0.0000,
            -0.1431, -0.1736, -0.1736, 0.0387, -1.1712, 0.0000, -0.0526, -0.1247, -0.1247, 0.0441,
            1.0124, 0.0000, -0.0010, -0.0918, -0.0917, -0.0130, -0.8538, -0.0000, 0.0174, -0.0691,
            -0.0691, -0.0832, 0.7333, -0.0000, 0.0110, -0.0523, -0.0523, -0.1249, -0.6127, 0.0000,
            -0.0102, -0.0397, -0.0397, -0.1194, 0.5137, 0.0000, -0.0354, -0.0301, -0.0301, -0.0722,
            -0.4142, -0.0000, -0.0545, -0.0223, -0.0223, -0.0067, 0.3271, 0.0001, -0.0607, -0.0154,
            -0.0152, 0.0477, -0.2393, -0.0000, -0.0522, -0.0102, -0.0103, 0.0660, 0.1590, -0.0000,
            -0.0301, -0.0053, -0.0054, 0.0454, -0.0795, 0.0000, 0.0001, 0.0002, 0.0003, 0.0003,
            0.0004,
        ];

        assert_eq_float_vec(&real_result, &expected_real, 1e-4);
        assert_eq_float_vec(&imag_result, &expected_imag, 1e-4);

        assert_eq!(&shape, &[21, 6])
    }
}
