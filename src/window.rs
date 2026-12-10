//! # Hann Window package
//!

use crate::util::cube_count_and_dim_1d;
use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn hann_window_kernel<F: Float>(output: &mut [F]) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    let pi_const = F::new(std::f32::consts::PI);
    let window_length = F::cast_from(output.len());
    let x = pi_const / window_length;

    output[ABSOLUTE_POS] = F::powf(F::sin(F::cast_from(ABSOLUTE_POS) * x), F::new(2.0_f32));
}

pub fn hann_window<F: Float + CubeElement>(client: &Client, window_size: usize) -> Vec<F> {
    if window_size == 0 {
        return Vec::new();
    }

    let output_handle = client.empty(window_size * core::mem::size_of::<F>());

    let (count, dim) = cube_count_and_dim_1d(window_size);

    unsafe {
        hann_window_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(output_handle.clone(), window_size),
        )
    };

    let bytes = client.read_one_unchecked(output_handle);
    F::from_bytes(&bytes).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, test_client};

    #[test]
    fn test_hann_window_3() {
        let result = hann_window::<f32>(&test_client(), 3);
        assert_close(&result, &[0.0, 0.75, 0.75], 1e-4);
    }

    #[test]
    fn test_hann_window_4() {
        let result = hann_window::<f32>(&test_client(), 4);
        assert_close(&result, &[0.0, 0.5, 1.0, 0.5], 1e-4);
    }

    #[test]
    fn test_hann_window_large() {
        let n = 4096;
        let result = hann_window::<f32>(&test_client(), n);
        assert_eq!(result.len(), n);
        assert!((result[2048] - 1.0).abs() < 1e-5);
        assert!((result[1024] - 0.5).abs() < 1e-5);
        let expected: Vec<f32> = (0..n)
            .map(|i| (std::f32::consts::PI * i as f32 / n as f32).sin().powi(2))
            .collect();
        assert_close(&result, &expected, 1e-5);
    }
}
