use cubecl::prelude::Client;

/// Client for the runtime the test suite runs on.
pub(crate) fn test_client() -> Client {
    cubecl::Device::Wgpu(Default::default()).client()
}

/// Asserts both slices have the same length and every element differs by at most `eps`.
pub(crate) fn assert_close(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual {}, expected {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= eps,
            "index {i}: actual {a}, expected {e} (eps {eps})"
        );
    }
}

/// CPU reference STFT in f64, matching `torch.stft` (reflect padding when `centered`).
///
/// Returns real and imaginary parts in row-major `[n_freqs, n_frames]` layout, plus the shape.
pub(crate) fn reference_stft(
    signal: &[f32],
    window: &[f32],
    n_fft: usize,
    hop: usize,
    centered: bool,
    one_sided: bool,
) -> (Vec<f32>, Vec<f32>, [usize; 2]) {
    let padded: Vec<f64> = if centered {
        let pad = n_fft / 2;
        let len = signal.len();
        signal[1..=pad]
            .iter()
            .rev()
            .chain(signal)
            .chain(signal[len - pad - 1..len - 1].iter().rev())
            .map(|&x| x as f64)
            .collect()
    } else {
        signal.iter().map(|&x| x as f64).collect()
    };

    let n_freqs = if one_sided { n_fft / 2 + 1 } else { n_fft };
    let n_frames = 1 + (padded.len() - n_fft) / hop;
    let mut real = vec![0.0f32; n_freqs * n_frames];
    let mut imag = vec![0.0f32; n_freqs * n_frames];

    for f in 0..n_freqs {
        for t in 0..n_frames {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for k in 0..n_fft {
                let x = padded[t * hop + k] * window[k] as f64;
                let angle = -2.0 * std::f64::consts::PI * (k * f) as f64 / n_fft as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            real[f * n_frames + t] = re as f32;
            imag[f * n_frames + t] = im as f32;
        }
    }

    (real, imag, [n_freqs, n_frames])
}
