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

/// Asserts that a few bins across the spectrum of `signal` match an f64 DFT, within `tolerance`
/// relative to the largest of them. For sizes where the full reference would take too long.
pub(crate) fn assert_bins_close(signal: &[f32], real: &[f32], imag: &[f32], tolerance: f64) {
    let n = signal.len();
    assert_eq!((real.len(), imag.len()), (n, n));
    let bins = [0, 1, n / 3, n / 2, n - n / 7, n - 2, n - 1];
    let expected = bins.map(|f| {
        signal
            .iter()
            .enumerate()
            .fold((0.0f64, 0.0f64), |(re, im), (k, &x)| {
                let angle = -2.0 * std::f64::consts::PI * ((k * f) % n) as f64 / n as f64;
                (re + x as f64 * angle.cos(), im + x as f64 * angle.sin())
            })
    });
    let peak = expected
        .iter()
        .fold(0.0f64, |m, (re, im)| m.max(re.hypot(*im)));
    for (f, (re, im)) in bins.into_iter().zip(expected) {
        let error = (real[f] as f64 - re).hypot(imag[f] as f64 - im);
        assert!(
            error <= tolerance * peak,
            "bin {f} of {n}: error {error}, peak {peak}"
        );
    }
}

/// A tone near the end of the spectrum, so that bins with a large index are not close to zero.
pub(crate) fn high_bin_signal(n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos() as f32)
        .collect()
}

fn reference_hz_to_mel(hz: f64, htk: bool) -> f64 {
    if htk {
        return 2595.0 * (1.0 + hz / 700.0).log10();
    }
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        hz / f_sp
    }
}

fn reference_mel_to_hz(mel: f64, htk: bool) -> f64 {
    if htk {
        return 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
    }
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

/// CPU reference for `librosa.mel_frequencies`, computed in f64.
pub(crate) fn reference_mel_frequencies(
    n_mels: usize,
    fmin: f32,
    fmax: f32,
    htk: bool,
) -> Vec<f32> {
    let lo = reference_hz_to_mel(fmin as f64, htk);
    let hi = reference_hz_to_mel(fmax as f64, htk);
    let step = if n_mels > 1 {
        (hi - lo) / (n_mels - 1) as f64
    } else {
        0.0
    };
    (0..n_mels)
        .map(|i| reference_mel_to_hz(lo + step * i as f64, htk) as f32)
        .collect()
}
