use cubecl::prelude::*;

use super::{DeviceTensor, StftOutput, fft::launch_inverse, stft::PreparedStft};
use crate::{
    config::StftConfig,
    util::{cube_2d_count_and_dims, cube_count_and_dim_1d},
};

/// Samples whose summed squared window is not above this stay 0 (the limit of `torch.istft`).
const MIN_WINDOW_SUM: f32 = 1e-11;

/// One unit per (sample, frame, batch) computes a sample of the inverse DFT. Slow, but works for
/// any `n_fft`.
#[cube(launch_unchecked)]
fn inverse_dft_kernel<F: Float>(
    real: &[F],
    imag: &[F],
    window: &[F],
    frames: &mut [F],
    batch: u32,
    n_freqs: u32,
    n_frames: u32,
    #[comptime] n_fft: usize,
) {
    let k = ABSOLUTE_POS_X as usize;
    let t = ABSOLUTE_POS_Y as usize;
    let b = ABSOLUTE_POS_Z as usize;
    let n_frames = n_frames as usize;
    if b >= batch as usize || k >= n_fft || t >= n_frames {
        terminate!();
    }

    let offset = b * n_freqs as usize * n_frames + t;
    let angle_step = F::new(2.0_f32 * core::f32::consts::PI) / F::cast_from(n_fft);
    let mut sum = real[offset];
    // `(k * f) % n_fft`, kept as a running value so that the product cannot overflow u32.
    let mut phase = k % n_fft;
    for f in 1..comptime!(n_fft / 2 + 1) {
        let at = offset + f * n_frames;
        let angle = angle_step * F::cast_from(phase);
        if 2 * f == n_fft {
            // The last bin of an even size has no mirrored twin and no imaginary part.
            sum += real[at] * F::cos(angle);
        } else {
            let term = real[at] * F::cos(angle) - imag[at] * F::sin(angle);
            sum += F::new(2.0_f32) * term;
        }
        phase = (phase + k) % n_fft;
    }
    frames[(b * n_frames + t) * n_fft + k] = sum / F::cast_from(n_fft) * window[k];
}

/// One unit per output sample adds up the frames that contain it and divides by the sum of their
/// squared windows.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn overlap_add_kernel<F: Float>(
    frames: &[F],
    window: &[F],
    output: &mut [F],
    samples: u32,
    start: u32,
    n_fft: u32,
    n_frames: u32,
    hop_length: u32,
    min_window_sum: f32,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let samples = samples as usize;
    let n_fft = n_fft as usize;
    let n_frames = n_frames as usize;
    let hop_length = hop_length as usize;
    let b = ABSOLUTE_POS / samples;
    let position = ABSOLUTE_POS % samples + start as usize;

    let mut sum = F::new(0.0_f32);
    let mut window_sum = F::new(0.0_f32);
    // From the last frame that starts at or before the sample, back to the first that reaches it.
    let mut remaining = min(position / hop_length + 1, n_frames);
    while remaining > 0 {
        let t = remaining - 1;
        let at = position - t * hop_length;
        if at < n_fft {
            let w = window[at];
            sum += frames[(b * n_frames + t) * n_fft + at];
            window_sum += w * w;
            remaining = t;
        } else {
            remaining = 0;
        }
    }

    if window_sum > F::cast_from(min_window_sum) {
        output[ABSOLUTE_POS] = sum / window_sum;
    } else {
        output[ABSOLUTE_POS] = F::new(0.0_f32);
    }
}

/// Turns an STFT, possibly modified, back into signals (like `librosa.istft`):
/// `[batch, n_freqs, n_frames]` → `[batch, samples]`.
///
/// `window` (`[win_length]`) and `config` must be those used for [`stft`](super::stft);
/// `config.pad_mode` and `config.window` are not used. If `config.onesided` is not set, the
/// frequencies above `n_fft / 2` are ignored.
///
/// Pass the number of samples of the original signal as `length` to get all of it back. With
/// `None` the result ends with the last complete hop, which can be a little earlier. Samples that
/// no window covers, or only with a weight close to zero, are 0.
///
/// This needs a buffer of `batch * n_frames * n_fft` numbers, about `n_fft / hop_length` times the
/// signal. Split very long signals or large batches, especially on the web, where a buffer may be
/// limited to 128 MiB: about 6 minutes of audio at 22.05 kHz with the default configuration.
pub fn istft<F: Float + CubeElement>(
    stft: &StftOutput<F>,
    window: &DeviceTensor<F>,
    config: &StftConfig,
    length: Option<usize>,
) -> DeviceTensor<F> {
    let prepared = PreparedStft::for_function("device::istft", window, config);
    let StftConfig {
        n_fft,
        hop_length,
        center,
        onesided,
        ..
    } = *config;
    let n_freqs = if onesided { n_fft / 2 + 1 } else { n_fft };
    assert_eq!(
        stft.real.shape(),
        stft.imag.shape(),
        "device::istft: real and imag must have the same shape"
    );
    let (batch, n_frames) = match *stft.real.shape() {
        [batch, freqs, n_frames] if freqs == n_freqs => (batch, n_frames),
        ref shape => panic!("device::istft: expected [batch, {n_freqs}, frames], got {shape:?}"),
    };
    assert!(n_frames > 0, "device::istft: the STFT has no frames");

    let start = if center { n_fft / 2 } else { 0 };
    let samples = length.unwrap_or(n_fft + hop_length * (n_frames - 1) - 2 * start);
    let client = stft.real.client();
    let output = DeviceTensor::<F>::empty(client, [batch, samples]);
    if output.is_empty() {
        return output;
    }

    let frames = DeviceTensor::<F>::empty(client, [batch, n_frames, n_fft]);
    match &prepared.fft {
        Some((plan, twiddles)) => launch_inverse(
            plan,
            twiddles,
            &stft.real,
            &stft.imag,
            &prepared.frame_window,
            &frames,
        ),
        None => launch_inverse_dft(stft, &prepared.frame_window, &frames),
    }

    let (count, dim) = cube_count_and_dim_1d(output.len());
    unsafe {
        overlap_add_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            frames.buffer_arg(),
            prepared.frame_window.buffer_arg(),
            output.buffer_arg(),
            samples as u32,
            start as u32,
            n_fft as u32,
            n_frames as u32,
            hop_length as u32,
            MIN_WINDOW_SUM,
        );
    }
    output
}

fn launch_inverse_dft<F: Float + CubeElement>(
    stft: &StftOutput<F>,
    window: &DeviceTensor<F>,
    frames: &DeviceTensor<F>,
) {
    let (&[batch, n_freqs, n_frames], n_fft) = (stft.real.shape(), window.len()) else {
        unreachable!("istft checks the shape")
    };
    assert!(
        batch <= 65_535,
        "device::istft: batch must be <= 65535, got {batch}"
    );
    let (count, dim) = cube_2d_count_and_dims(n_fft as u32, n_frames as u32);
    let CubeCount::Static(cubes_x, cubes_y, _) = count else {
        unreachable!("cube_2d_count_and_dims returns a static count")
    };
    unsafe {
        inverse_dft_kernel::launch_unchecked::<F>(
            stft.real.client(),
            CubeCount::Static(cubes_x, cubes_y, batch as u32),
            dim,
            stft.real.buffer_arg(),
            stft.imag.buffer_arg(),
            window.buffer_arg(),
            frames.buffer_arg(),
            batch as u32,
            n_freqs as u32,
            n_frames as u32,
            n_fft,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{PadMode, Window},
        device::{stft, window},
        test_utils::{assert_close, test_client},
    };

    /// Deterministic noise between -0.5 and 0.5, different for every seed.
    fn noise(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 + seed * 104_729) % 1009) as f32 / 1009.0 - 0.5)
            .collect()
    }

    fn config(n_fft: usize, hop_length: usize) -> StftConfig {
        StftConfig {
            n_fft,
            hop_length,
            ..Default::default()
        }
    }

    /// STFT and back, for signals of shape `[batch, samples]`.
    fn round_trip(
        signals: &[f32],
        batch: usize,
        config: &StftConfig,
        length: Option<usize>,
    ) -> DeviceTensor<f32> {
        let client = test_client();
        let signals = DeviceTensor::from_slice(&client, signals, [batch, signals.len() / batch]);
        let window = window::<f32>(&client, config.window, config.window_len());
        istft(&stft(&signals, &window, config), &window, config, length)
    }

    fn assert_round_trip(config: &StftConfig, tolerance: f32) {
        let samples = 4 * config.n_fft + 3;
        let signals = [noise(samples, 1), noise(samples, 2)].concat();
        let out = round_trip(&signals, 2, config, Some(samples));
        assert_eq!(out.shape(), &[2, samples]);
        let error = out
            .to_vec()
            .iter()
            .zip(&signals)
            .fold(0.0f32, |m, (a, e)| m.max((a - e).abs()));
        // The peak of the signals is 0.5.
        assert!(error <= 0.5 * tolerance, "{config:?}: error {error}");
    }

    #[test]
    fn test_round_trip() {
        for (n_fft, hop) in [(4, 1), (8, 4), (400, 160), (512, 128), (2048, 512)] {
            assert_round_trip(&config(n_fft, hop), 2e-6);
        }
    }

    #[test]
    fn test_round_trip_without_fft() {
        for (n_fft, hop) in [(1, 1), (2, 1), (7, 3), (14, 5), (441, 110)] {
            let config = StftConfig {
                window: Window::Hamming,
                ..config(n_fft, hop)
            };
            assert_round_trip(&config, 1e-5);
        }
    }

    #[test]
    fn test_round_trip_options() {
        let base = config(400, 160);
        for window in [Window::Hann, Window::Hamming, Window::Blackman] {
            assert_round_trip(
                &StftConfig {
                    window,
                    hop_length: 100,
                    ..base.clone()
                },
                2e-6,
            );
        }
        for pad_mode in [PadMode::Constant, PadMode::Reflect, PadMode::Edge] {
            assert_round_trip(
                &StftConfig {
                    pad_mode,
                    ..base.clone()
                },
                2e-6,
            );
        }
        assert_round_trip(
            &StftConfig {
                onesided: false,
                ..base
            },
            2e-6,
        );
        assert_round_trip(
            &StftConfig {
                win_length: Some(400),
                ..config(512, 128)
            },
            2e-6,
        );
    }

    /// `re = (5f + 3t) mod 7 - 3`, `im = (3f + 5t) mod 7 - 3`, with 5 frequencies and 4 frames.
    /// Not the STFT of any signal, and with imaginary parts at the first and last frequency.
    fn modified_spectrum() -> StftOutput<f32> {
        let client = test_client();
        let part = |a: usize, b: usize| {
            let data: Vec<f32> = (0..20)
                .map(|i| ((a * (i / 4) + b * (i % 4)) % 7) as f32 - 3.0)
                .collect();
            DeviceTensor::from_slice(&client, &data, [1, 5, 4])
        };
        StftOutput {
            real: part(5, 3),
            imag: part(3, 5),
        }
    }

    fn invert_modified(center: bool, length: Option<usize>) -> Vec<f32> {
        let config = StftConfig {
            center,
            ..config(8, 4)
        };
        let window = window::<f32>(&test_client(), Window::Hann, 8);
        istft(&modified_spectrum(), &window, &config, length).to_vec()
    }

    /// `librosa.istft(S, n_fft=8, hop_length=4)`
    const MODIFIED: [f32; 12] = [
        0.0, -2.668401, -0.875, 2.139806, 0.875, -0.505922, 0.0, -2.155838, 0.875, 0.660744, 0.0,
        -0.022673,
    ];

    #[test]
    fn test_modified_spectrum_matches_librosa() {
        assert_close(&invert_modified(true, None), &MODIFIED, 1e-5);

        let tail = [0.875, 1.853553, -1.25];
        let expected = [&MODIFIED[..], &tail].concat();
        assert_close(&invert_modified(true, Some(15)), &expected, 1e-5);

        let head = [0.0, -4.207107, -0.5, -0.621320];
        let expected = [&head[..], &MODIFIED, &tail, &[-6.681981]].concat();
        assert_close(&invert_modified(false, None), &expected, 1e-5);
    }

    #[test]
    fn test_default_length() {
        let length = |samples: usize, n_fft: usize, hop: usize| {
            round_trip(&noise(samples, 1), 1, &config(n_fft, hop), None).len()
        };
        assert_eq!(length(4000, 512, 128), 3968);
        assert_eq!(length(20, 7, 3), 19);
    }

    #[test]
    fn test_uncovered_samples_are_zero() {
        // The hop is longer than the window, so some samples are in no frame.
        let signal = noise(40, 1);
        let out = round_trip(&signal, 1, &config(8, 10), Some(40)).to_vec();
        assert!(out.iter().all(|x| x.is_finite()));
        for i in [4, 5, 6, 14, 15, 16, 24, 25, 26, 34, 35, 36] {
            assert_eq!(out[i], 0.0, "sample {i}");
        }
        assert_close(&out[..4], &signal[..4], 1e-5);

        // Without centring, the first sample is only seen through the zero of the window.
        let signal = noise(20, 1);
        let not_centred = StftConfig {
            center: false,
            ..config(8, 4)
        };
        let out = round_trip(&signal, 1, &not_centred, None).to_vec();
        assert_eq!(out[0], 0.0);
        assert_close(&out[1..], &signal[1..], 1e-5);
    }

    #[test]
    fn test_length_beyond_frames() {
        let out = invert_modified(true, Some(30));
        assert_eq!(out.len(), 30);
        assert_close(&out[..12], &MODIFIED, 1e-5);
        assert_eq!(out[16..], [0.0; 14]);
    }

    #[test]
    fn test_zero_length() {
        assert!(invert_modified(true, Some(0)).is_empty());
    }

    #[test]
    fn test_many_frames() {
        // More frames than cubes allowed in one dispatch dimension.
        let signal = noise(70_000, 1);
        let out = round_trip(&signal, 1, &config(16, 1), Some(70_000));
        assert_close(&out.to_vec(), &signal, 2e-6);
    }

    fn invert_shapes(real: &[usize], imag: &[usize]) {
        let client = test_client();
        let zeros = |shape: &[usize]| {
            let data = vec![0.0f32; shape.iter().product()];
            DeviceTensor::from_slice(&client, &data, shape)
        };
        let stft = StftOutput {
            real: zeros(real),
            imag: zeros(imag),
        };
        let window = window::<f32>(&client, Window::Hann, 8);
        istft(&stft, &window, &config(8, 4), None);
    }

    #[test]
    #[should_panic(expected = "device::istft: expected [batch, 5, frames]")]
    fn test_rejects_wrong_number_of_frequencies() {
        invert_shapes(&[1, 8, 4], &[1, 8, 4]);
    }

    #[test]
    #[should_panic(expected = "device::istft: expected [batch, 5, frames]")]
    fn test_rejects_2d() {
        invert_shapes(&[5, 4], &[5, 4]);
    }

    #[test]
    #[should_panic(expected = "device::istft: real and imag must have the same shape")]
    fn test_rejects_different_shapes() {
        invert_shapes(&[1, 5, 4], &[1, 5, 3]);
    }
}
