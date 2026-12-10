use cubecl::prelude::*;

use crate::util::cube_2d_count_and_dims;

#[cube(launch_unchecked)]
fn stft_kernel<F: Float>(
    input: &[F],
    window: &[F],
    output_real: &mut Tensor<F>,
    output_imag: &mut Tensor<F>,
    #[comptime] n_fft: usize,
    #[comptime] hop_length: usize,
) {
    // TODO: Originally PyTorch accept Tensor here where dim=[n_batch, wav] for batch processing
    // currently I don't need to process multiple signals or one signal split into multiple batches
    // PyTorch accepts window_size or window itself, to not complicate interface window need to
    // be generated outside of this function and provided as array, this allows you to choose
    // what window function you will use and also will allow you to cache window content for
    // later use
    let win_len = n_fft;

    let ω = ABSOLUTE_POS_X as usize;
    let m = ABSOLUTE_POS_Y as usize;
    if ω >= output_real.shape(0) || m >= output_real.shape(1) {
        terminate!();
    }
    let seg_start = m * hop_length;

    // Prepare segment
    let mut segment = Array::<F>::new(win_len);
    for i in 0..win_len {
        segment[i] = input[seg_start + i] * window[i];
    }

    // Calculate FFT
    // Precompute the angle increment
    let angle_increment = F::new(-2.0_f32 * std::f32::consts::PI) / F::cast_from(n_fft);

    let mut real = F::new(0.0_f32);
    let mut imag = F::new(0.0_f32);

    #[unroll(true)]
    for k in 0..win_len {
        let angle = angle_increment * F::cast_from(k) * F::cast_from(ω);
        real += segment[k] * F::cos(angle);
        imag += segment[k] * F::sin(angle);
    }

    let real_idx = m * output_real.stride(1) + ω * output_real.stride(0);
    output_real[real_idx] = real;
    let imag_idx = m * output_imag.stride(1) + ω * output_imag.stride(0);
    output_imag[imag_idx] = imag;
}

pub fn stft<F: Float + CubeElement>(
    client: &Client,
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

    assert!(hop_length > 0, "stft: hop_length must be > 0");

    let signal: Vec<F> = if centered {
        // Reflect padding, like torch.stft(center=True, pad_mode="reflect").
        // TODO: Allow to configure behavior of padding
        let pad = n_fft / 2;
        assert!(
            input.len() > pad,
            "stft: signal too short for reflect padding ({} samples, need > {pad})",
            input.len()
        );
        let mut padded = Vec::with_capacity(input.len() + 2 * pad);
        padded.extend(input[1..=pad].iter().rev());
        padded.extend_from_slice(input);
        padded.extend(input[input.len() - pad - 1..input.len() - 1].iter().rev());
        padded
    } else {
        assert!(
            input.len() >= n_fft,
            "stft: signal too short ({} samples, need >= n_fft = {n_fft})",
            input.len()
        );
        input.to_vec()
    };

    let input_size = signal.len();

    // # Configure CubeCL

    let elem_size = core::mem::size_of::<F>();
    // ## Inputs
    let input_handle = client.create_from_slice(F::as_bytes(&signal));
    let window_handle = client.create_from_slice(F::as_bytes(window));

    // ## Outputs
    // Shape:
    // From PyTensor: https://docs.pytorch.org/docs/stable/generated/torch.stft.html
    // N is the number of frequency samples, (n_fft // 2) + 1 for onesided=True, or otherwise n_fft.
    // T is the number of frames, 1 + L // hop_length for center=True,
    // or 1 + (L - n_fft) // hop_length otherwise.
    let n_freqs = if one_sided { 1 + n_fft / 2 } else { n_fft };
    let n_frames = 1 + (input_size - n_fft) / hop_length;

    let shape = vec![n_freqs, n_frames];
    let output_real = client.empty(n_freqs * n_frames * elem_size);
    let output_imag = client.empty(n_freqs * n_frames * elem_size);
    // SAFETY: each handle holds n_freqs * n_frames elements, laid out row-major.
    let output_arg = |handle: &cubecl::server::Handle| unsafe {
        TensorArg::from_raw_parts(
            handle.clone(),
            vec![n_frames, 1].into(),
            shape.clone().into(),
        )
    };

    let (count, dim) = cube_2d_count_and_dims(n_freqs as u32, n_frames as u32);
    unsafe {
        stft_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), input_size),
            BufferArg::from_raw_parts(window_handle.clone(), window.len()),
            output_arg(&output_real),
            output_arg(&output_imag),
            n_fft,
            hop_length,
        );
    }

    let real_result = F::from_bytes(&client.read_one_unchecked(output_real)).to_vec();
    let imag_result = F::from_bytes(&client.read_one_unchecked(output_imag)).to_vec();

    (real_result, imag_result, shape)
}

#[cfg(test)]
mod test {
    use crate::test_utils::reference_stft;
    use crate::test_utils::{assert_close, test_client};
    use crate::{stft::*, window::hann_window};

    /// `torch.stft(arange(80), 40, 16, window=hann_window(40), return_complex=True)`
    fn torch_expected() -> ([f32; 126], [f32; 126]) {
        let expected_real: [f32; 126] = [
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

        let expected_imag: [f32; 126] = [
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

        (expected_real, expected_imag)
    }

    #[test]
    fn test_sftf() {
        let client = test_client();

        let input: Vec<f32> = (0..80).map(|x| x as f32).collect();
        let window: Vec<f32> = hann_window::<f32>(&client, 40);

        let (real_result, imag_result, shape) =
            stft::<f32>(&client, &input, &window, 40, 16, true, true);

        let (expected_real, expected_imag) = torch_expected();

        assert_close(&real_result, &expected_real, 1e-4);
        assert_close(&imag_result, &expected_imag, 1e-4);

        assert_eq!(&shape, &[21, 6])
    }

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|x| x as f32).collect()
    }

    #[test]
    fn test_reference_matches_torch_literals() {
        let window = hann_window::<f32>(&test_client(), 40);
        let (real, imag, shape) = reference_stft(&ramp(80), &window, 40, 16, true, true);
        let (expected_real, expected_imag) = torch_expected();
        assert_eq!(shape, [21, 6]);
        assert_close(&real, &expected_real, 1e-3);
        assert_close(&imag, &expected_imag, 1e-3);
    }

    #[test]
    fn test_stft_not_centered() {
        let client = test_client();
        let input = ramp(80);
        let window = hann_window::<f32>(&client, 40);
        let (real, imag, shape) = stft::<f32>(&client, &input, &window, 40, 16, false, true);
        let (ref_real, ref_imag, ref_shape) = reference_stft(&input, &window, 40, 16, false, true);
        assert_eq!(shape, vec![21, 3]);
        assert_eq!(ref_shape, [21, 3]);
        assert_close(&real, &ref_real, 1e-3);
        assert_close(&imag, &ref_imag, 1e-3);
    }

    #[test]
    fn test_stft_large() {
        let client = test_client();
        let input: Vec<f32> = (0..4096)
            .map(|t| (2.0 * std::f32::consts::PI * 440.0 * t as f32 / 16_000.0).sin())
            .collect();
        let window = hann_window::<f32>(&client, 64);
        let (real, imag, shape) = stft::<f32>(&client, &input, &window, 64, 16, true, true);
        let (ref_real, ref_imag, _) = reference_stft(&input, &window, 64, 16, true, true);
        assert_eq!(shape, vec![33, 257]);
        assert_close(&real, &ref_real, 1e-2);
        assert_close(&imag, &ref_imag, 1e-2);
    }

    #[test]
    #[should_panic(expected = "stft: signal too short")]
    fn test_stft_short_signal_panics() {
        let client = test_client();
        let window = hann_window::<f32>(&client, 40);
        stft::<f32>(&client, &ramp(10), &window, 40, 16, true, true);
    }

    #[test]
    #[should_panic(expected = "stft: hop_length must be > 0")]
    fn test_stft_zero_hop_panics() {
        let client = test_client();
        let window = hann_window::<f32>(&client, 40);
        stft::<f32>(&client, &ramp(80), &window, 40, 0, true, true);
    }
}
