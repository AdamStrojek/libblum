use core::f64::consts::PI;

use cubecl::prelude::*;

use super::DeviceTensor;
use crate::config::Window;

/// Periodic window of length `n` (like `scipy.signal.get_window` with `fftbins=True`), shape
/// `[n]`.
///
/// Computed on the CPU in f64 and uploaded, because the accuracy of `cos` differs between GPUs.
pub fn window<F: Float + CubeElement>(
    client: &Client,
    window: Window,
    n: usize,
) -> DeviceTensor<F> {
    let [a0, a1, a2] = match window {
        Window::Hann => [0.5, 0.5, 0.0],
        Window::Hamming => [0.54, 0.46, 0.0],
        Window::Blackman => [0.42, 0.5, 0.08],
    };
    let samples: Vec<F> = (0..n)
        .map(|i| {
            if n == 1 {
                return F::new(1.0);
            }
            let angle = 2.0 * PI * i as f64 / n as f64;
            F::new((a0 - a1 * angle.cos() + a2 * (2.0 * angle).cos()) as f32)
        })
        .collect();
    DeviceTensor::from_slice(client, &samples, [n])
}

/// Periodic Hann window of length `n` (like `torch.hann_window`), shape `[n]`.
pub fn hann_window<F: Float + CubeElement>(client: &Client, n: usize) -> DeviceTensor<F> {
    window(client, Window::Hann, n)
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

    #[test]
    fn test_windows_match_scipy() {
        // scipy.signal.get_window(name, 8, fftbins=True)
        let cases = [
            (Window::Hann, [0.0, 0.1464466, 0.5, 0.8535534, 1.0]),
            (Window::Hamming, [0.08, 0.2147309, 0.54, 0.8652691, 1.0]),
            (Window::Blackman, [0.0, 0.0664466, 0.34, 0.7735534, 1.0]),
        ];
        for (kind, half) in cases {
            let out = window::<f32>(&test_client(), kind, 8).to_vec();
            let [a, b, c, d, e] = half;
            assert_close(&out, &[a, b, c, d, e, d, c, b], 1e-6);
        }
    }

    #[test]
    fn test_window_of_length_one_and_zero() {
        for kind in [Window::Hann, Window::Hamming, Window::Blackman] {
            assert_eq!(window::<f32>(&test_client(), kind, 1).to_vec(), vec![1.0]);
            assert!(window::<f32>(&test_client(), kind, 0).is_empty());
        }
    }
}
