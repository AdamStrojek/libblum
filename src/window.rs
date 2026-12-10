//! # Hann Window package
//!

use cubecl::prelude::*;

/// Periodic Hann window of length `window_size`, read back to the host.
pub fn hann_window<F: Float + CubeElement>(client: &Client, window_size: usize) -> Vec<F> {
    crate::device::hann_window::<F>(client, window_size).to_vec()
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
