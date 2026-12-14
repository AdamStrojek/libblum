use core::f64::consts::PI;

/// How to compute the FFT of real frames of `n_fft` samples.
///
/// A frame is packed into `n_fft / 2` complex numbers, so only that half is factored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FftPlan {
    pub n_fft: usize,
    /// Radices of `n_fft / 2` in stage order, each 2, 3, 4 or 5.
    pub radices: Vec<usize>,
}

impl FftPlan {
    /// Returns `None` if the FFT cannot handle `n_fft`: it is odd or below 4, its half has a
    /// prime factor above 5, or a frame of `elem_size`-byte numbers does not fit in
    /// `max_shared_memory` bytes.
    pub fn new(n_fft: usize, elem_size: usize, max_shared_memory: usize) -> Option<Self> {
        if n_fft < 4 || !n_fft.is_multiple_of(2) || n_fft * elem_size > max_shared_memory {
            return None;
        }
        let mut rest = n_fft / 2;
        let mut radices = Vec::new();
        for radix in [4, 2, 3, 5] {
            while rest.is_multiple_of(radix) {
                radices.push(radix);
                rest /= radix;
            }
        }
        (rest == 1).then_some(Self { n_fft, radices })
    }

    /// `cos(-2πk / n_fft)` for every `k` in `0..n_fft`, followed by the same sines.
    ///
    /// Computed here in f64, because WGSL allows large errors in `sin` and `cos`.
    pub fn twiddles(&self) -> Vec<f32> {
        let angle = |k: usize| -2.0 * PI * k as f64 / self.n_fft as f64;
        let cos = (0..self.n_fft).map(|k| angle(k).cos() as f32);
        let sin = (0..self.n_fft).map(|k| angle(k).sin() as f32);
        cos.chain(sin).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEBGPU_SHARED_MEMORY: usize = 16_384;

    fn plan(n_fft: usize) -> Option<FftPlan> {
        FftPlan::new(n_fft, 4, WEBGPU_SHARED_MEMORY)
    }

    #[test]
    fn test_supported_sizes() {
        for n_fft in [4, 6, 400, 480, 512, 2048] {
            let plan = plan(n_fft).unwrap_or_else(|| panic!("{n_fft} should be supported"));
            assert_eq!(plan.n_fft, n_fft);
            assert_eq!(plan.radices.iter().product::<usize>(), n_fft / 2);
            assert!(plan.radices.iter().all(|r| (2..=5).contains(r)));
        }
    }

    #[test]
    fn test_unsupported_sizes() {
        for n_fft in [0, 1, 2, 7, 14, 257, 441] {
            assert_eq!(plan(n_fft), None, "{n_fft}");
        }
    }

    #[test]
    fn test_shared_memory_limit() {
        assert!(plan(4096).is_some());
        assert!(plan(8192).is_none());
    }

    #[test]
    fn test_twiddles() {
        let twiddles = plan(8).unwrap().twiddles();
        assert_eq!(twiddles.len(), 16);
        let h = core::f32::consts::FRAC_1_SQRT_2;
        for (k, (cos, sin)) in [(1.0, 0.0), (h, -h), (0.0, -1.0)].into_iter().enumerate() {
            assert!((twiddles[k] - cos).abs() < 1e-7, "cos {k}");
            assert!((twiddles[8 + k] - sin).abs() < 1e-7, "sin {k}");
        }
    }
}
