use crate::{
    config::StftConfig,
    device::{DeviceTensor, PreparedStft, StftOutput},
    util::cube_count_and_dim_1d,
};
use cubecl::prelude::*;

// #[cube] code cannot use iterator adaptors, so indexed loops are required.
#[allow(clippy::needless_range_loop)]
#[cube(launch_unchecked)]
fn fft_kernel<F: Float>(input: &[F], output_real: &mut [F], output_imag: &mut [F]) {
    if ABSOLUTE_POS >= input.len() {
        terminate!();
    }

    let mut real = F::new(0.0_f32);
    let mut imag = F::new(0.0_f32);

    // Precompute the angle increment
    let n_fft = F::cast_from(input.len());
    let angle_increment = F::new(-2.0_f32 * std::f32::consts::PI) / n_fft;

    let n = ABSOLUTE_POS;

    // `(k * n) % len`, kept as a running value so that the product cannot overflow u32. The small
    // exact phase also keeps f32 accurate for large inputs.
    let mut phase = 0usize;
    for k in 0..input.len() {
        let angle = angle_increment * F::cast_from(phase);

        // Combine the multiplication and addition
        real += input[k] * F::cos(angle);
        imag += input[k] * F::sin(angle);
        phase = (phase + n) % input.len();
    }

    // Store the real and imaginary parts in an interleaved manner
    output_real[ABSOLUTE_POS] = F::cast_from(real); // Real part
    output_imag[ABSOLUTE_POS] = F::cast_from(imag); // Imaginary part
}

/// The STFT of a single frame with a window of ones; `None` if the FFT does not support the size.
fn fast_fft(client: &Client, input: &[f32]) -> Option<StftOutput<f32>> {
    let n = input.len();
    let config = StftConfig {
        n_fft: n,
        hop_length: 1,
        center: false,
        onesided: false,
        ..Default::default()
    };
    let window = DeviceTensor::from_slice(client, &vec![1.0; n], [n]);
    let stft = PreparedStft::new(&window, &config);
    stft.uses_fft()
        .then(|| stft.compute(&DeviceTensor::from_slice(client, input, [n])))
}

/// Discrete Fourier transform of a real signal: the real and imaginary parts of all `n`
/// frequencies (like `numpy.fft.fft`).
///
/// Fast for the sizes listed at [`device::stft`](crate::device::stft); other sizes are computed
/// directly, which is much slower.
pub fn fft(client: &Client, input: &[f32]) -> (Box<[f32]>, Box<[f32]>) {
    let n = input.len();
    if n == 0 {
        return (Box::default(), Box::default());
    }
    if let Some(spectrum) = fast_fft(client, input) {
        return (spectrum.real.to_vec().into(), spectrum.imag.to_vec().into());
    }

    let size = size_of_val(input);

    let input_handle = client.create_from_slice(f32::as_bytes(input));
    let real_handle = client.empty(size);
    let imag_handle = client.empty(size);

    let (count, dim) = cube_count_and_dim_1d(n);

    unsafe {
        fft_kernel::launch_unchecked::<f32>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), n),
            BufferArg::from_raw_parts(real_handle.clone(), n),
            BufferArg::from_raw_parts(imag_handle.clone(), n),
        )
    };

    let binding = client.read_one_unchecked(real_handle);
    let real = f32::from_bytes(&binding);
    let binding = client.read_one_unchecked(imag_handle);
    let imag = f32::from_bytes(&binding);

    (Box::from(real), Box::from(imag))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_bins_close, assert_close, high_bin_signal, test_client};

    #[test]
    fn test_fft() {
        // >>> torch.fft.fft(torch.arange(4))
        // tensor([ 6.+0.j, -2.+2.j, -2.+0.j, -2.-2.j])
        let (real, imag) = fft(&test_client(), &[0.0, 1.0, 2.0, 3.0]);
        assert_close(&real, &[6.0, -2.0, -2.0, -2.0], 1e-4);
        assert_close(&imag, &[0.0, 2.0, 0.0, -2.0], 1e-4);
    }

    /// Compares with an f64 DFT; `tolerance` is relative to the largest reference value.
    fn assert_matches_reference(n: usize, tolerance: f32) {
        let input: Vec<f32> = (0..n).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
        let (real, imag) = fft(&test_client(), &input);

        let mut ref_real = vec![0.0f32; n];
        let mut ref_imag = vec![0.0f32; n];
        for f in 0..n {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (k, &x) in input.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * ((k * f) % n) as f64 / n as f64;
                re += x as f64 * angle.cos();
                im += x as f64 * angle.sin();
            }
            ref_real[f] = re as f32;
            ref_imag[f] = im as f32;
        }
        let peak = ref_real
            .iter()
            .chain(&ref_imag)
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert_close(&real, &ref_real, tolerance * peak);
        assert_close(&imag, &ref_imag, tolerance * peak);
    }

    #[test]
    fn test_large_dft_matches_reference() {
        // Not an FFT size: the angle must not be computed from the raw f32 product k * n.
        assert_matches_reference(8191, 1e-5);
    }

    #[test]
    fn test_index_product_beyond_u32() {
        // Too large for the FFT, and (n - 1)² does not fit in u32.
        let input = high_bin_signal(72_000);
        let (real, imag) = fft(&test_client(), &input);
        assert_bins_close(&input, &real, &imag, 1e-4);
    }

    #[test]
    fn test_fft_matches_reference_tightly() {
        for n in [400, 4096] {
            assert_matches_reference(n, 1e-6);
        }
    }

    #[test]
    fn test_fft_unsupported_sizes() {
        for n in [1, 2, 7, 441] {
            assert_matches_reference(n, 1e-5);
        }
    }
}
