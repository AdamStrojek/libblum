use cubecl::prelude::*;

use super::DeviceTensor;
use crate::util::cube_count_and_dim_1d;

#[cube(launch_unchecked)]
fn hann_window_kernel<F: Float>(output: &mut [F]) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    let x = F::new(core::f32::consts::PI) / F::cast_from(output.len());
    output[ABSOLUTE_POS] = F::powf(F::sin(F::cast_from(ABSOLUTE_POS) * x), F::new(2.0_f32));
}

/// Periodic Hann window of length `n` (like `torch.hann_window`), shape `[n]`.
pub fn hann_window<F: Float + CubeElement>(client: &Client, n: usize) -> DeviceTensor<F> {
    let output = DeviceTensor::<F>::empty(client, [n]);
    if n == 0 {
        return output;
    }

    let (count, dim) = cube_count_and_dim_1d(n);
    unsafe {
        hann_window_kernel::launch_unchecked::<F>(client, count, dim, output.buffer_arg());
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, test_client};

    #[test]
    fn test_device_hann_matches_host() {
        let client = test_client();
        let n = 2048;
        let device = hann_window::<f32>(&client, n);
        assert_eq!(device.shape(), &[n]);
        let expected: Vec<f32> = (0..n)
            .map(|i| (std::f32::consts::PI * i as f32 / n as f32).sin().powi(2))
            .collect();
        assert_close(&device.to_vec(), &expected, 1e-6);
    }
}
