use cubecl::prelude::*;

use super::DeviceTensor;
use crate::{
    config::{DbConfig, DbReference},
    util::cube_count_and_dim_1d,
};

/// `10 · (log10(max(x, amin)) − log_reference)`, or `20 · (log10(max(|x|, amin)) − ...)` for
/// amplitudes.
#[cube(launch_unchecked)]
fn db_kernel(
    input: &[f32],
    output: &mut [f32],
    amin: f32,
    log_reference: f32,
    #[comptime] amplitude: bool,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let mut value = input[ABSOLUTE_POS];
    let mut factor = 10.0_f32;
    if comptime!(amplitude) {
        value = value.abs();
        factor = 20.0_f32;
    }
    let log10 = f32::ln(max(value, amin)) / core::f32::consts::LN_10;
    output[ABSOLUTE_POS] = factor * (log10 - log_reference);
}

/// Maximum of every row of a `[rows, row_len]` buffer.
#[cube(launch_unchecked)]
fn row_max_kernel(input: &[f32], output: &mut [f32], row_len: u32) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let row_len = row_len as usize;
    let start = ABSOLUTE_POS * row_len;
    let mut peak = input[start];
    for i in 1..row_len {
        peak = max(peak, input[start + i]);
    }
    output[ABSOLUTE_POS] = peak;
}

/// Raises every value to at least `top_db` below the peak of its recording. With `subtract_peak`
/// the peak then becomes 0 dB.
#[cube(launch_unchecked)]
fn peak_kernel(
    db: &mut [f32],
    peaks: &[f32],
    per_recording: u32,
    top_db: f32,
    #[comptime] subtract_peak: bool,
) {
    if ABSOLUTE_POS >= db.len() {
        terminate!();
    }
    let peak = peaks[ABSOLUTE_POS / per_recording as usize];
    let limited = max(db[ABSOLUTE_POS], peak - top_db);
    if comptime!(subtract_peak) {
        db[ABSOLUTE_POS] = limited - peak;
    } else {
        db[ABSOLUTE_POS] = limited;
    }
}

fn row_max(input: &DeviceTensor<f32>, rows: usize) -> DeviceTensor<f32> {
    let client = input.client();
    let output = DeviceTensor::<f32>::empty(client, [rows]);
    let (count, dim) = cube_count_and_dim_1d(rows);
    unsafe {
        row_max_kernel::launch_unchecked(
            client,
            count,
            dim,
            input.buffer_arg(),
            output.buffer_arg(),
            (input.len() / rows) as u32,
        );
    }
    output
}

/// Converts a power spectrogram `[batch, bins, frames]` to decibels, `10 · log10(power)` (like
/// `librosa.power_to_db`); the shape stays the same.
///
/// The peak used by `top_db` and [`DbReference::Peak`] is that of each recording, as in librosa 1.0,
/// so a batch gives the same result as separate calls. NaN is not detected; it usually comes out
/// as the lowest level.
pub fn power_to_db(power: &DeviceTensor<f32>, config: &DbConfig) -> DeviceTensor<f32> {
    to_db("device::power_to_db", power, false, config)
}

/// Converts an amplitude spectrogram `[batch, bins, frames]` to decibels, `20 · log10(abs(amplitude))`
/// (like `librosa.amplitude_to_db`). Use it with [`DbConfig::amplitude`], whose `reference` and
/// `amin` are amplitudes; otherwise it works like [`power_to_db`].
pub fn amplitude_to_db(amplitude: &DeviceTensor<f32>, config: &DbConfig) -> DeviceTensor<f32> {
    to_db("device::amplitude_to_db", amplitude, true, config)
}

fn to_db(
    name: &str,
    input: &DeviceTensor<f32>,
    amplitude: bool,
    config: &DbConfig,
) -> DeviceTensor<f32> {
    let DbConfig {
        reference,
        amin,
        top_db,
    } = *config;
    // GPUs may treat subnormal numbers as zero, whose logarithm is -inf.
    assert!(
        amin > 0.0 && amin.is_normal(),
        "{name}: amin must be a positive normal number, got {amin}"
    );
    let log_reference = match reference {
        DbReference::Value(value) => {
            assert!(
                value.is_finite(),
                "{name}: reference must be finite, got {value}"
            );
            value.abs().max(amin).log10()
        }
        DbReference::Peak => 0.0,
    };
    if let Some(top_db) = top_db {
        assert!(top_db >= 0.0, "{name}: top_db must be >= 0, got {top_db}");
    }
    let &[batch, bins, frames] = input.shape() else {
        panic!(
            "{name}: expected [batch, bins, frames], got {:?}",
            input.shape()
        );
    };

    let client = input.client();
    let db = DeviceTensor::<f32>::empty(client, input.shape());
    if db.is_empty() {
        return db;
    }
    let (count, dim) = cube_count_and_dim_1d(db.len());
    unsafe {
        db_kernel::launch_unchecked(
            client,
            count.clone(),
            dim,
            input.buffer_arg(),
            db.buffer_arg(),
            amin,
            log_reference,
            amplitude,
        );
    }

    let subtract_peak = reference == DbReference::Peak;
    if top_db.is_some() || subtract_peak {
        // Two steps, so that no single GPU thread scans a whole recording.
        let peaks = row_max(&row_max(&db, batch * bins), batch);
        unsafe {
            peak_kernel::launch_unchecked(
                client,
                count,
                dim,
                db.buffer_arg(),
                peaks.buffer_arg(),
                (bins * frames) as u32,
                top_db.unwrap_or(f32::MAX),
                subtract_peak,
            );
        }
    }
    db
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, test_client};

    fn db(power: &[f32], shape: [usize; 3], config: &DbConfig) -> Vec<f32> {
        let power = DeviceTensor::from_slice(&test_client(), power, shape);
        let out = power_to_db(&power, config);
        assert_eq!(out.shape(), &shape);
        out.to_vec()
    }

    #[test]
    fn test_matches_librosa_definition() {
        let out = db(&[1.0, 0.1, 0.0], [1, 1, 3], &DbConfig::default());
        assert_close(&out, &[0.0, -10.0, -80.0], 1e-4);
    }

    #[test]
    fn test_reference() {
        let config = DbConfig {
            reference: DbReference::Value(0.1),
            ..Default::default()
        };
        let out = db(&[1.0, 0.1, 0.0], [1, 1, 3], &config);
        assert_close(&out, &[10.0, 0.0, -70.0], 1e-4);
    }

    #[test]
    fn test_without_top_db() {
        let config = DbConfig {
            top_db: None,
            ..Default::default()
        };
        let out = db(&[1.0, 0.1, 0.0], [1, 1, 3], &config);
        assert_close(&out, &[0.0, -10.0, -100.0], 1e-4);
    }

    #[test]
    fn test_peak_is_found_in_any_bin_and_frame() {
        let peak = 2 * 300 + 299;
        let mut power = vec![1e-9; 3 * 300];
        power[peak] = 100.0;
        let mut expected = vec![-60.0; 3 * 300];
        expected[peak] = 20.0;
        let out = db(&power, [1, 3, 300], &DbConfig::default());
        assert_close(&out, &expected, 1e-4);
    }

    #[test]
    fn test_batch_rows_are_independent() {
        let out = db(&[1.0, 0.0, 1e-6, 0.0], [2, 1, 2], &DbConfig::default());
        assert_close(&out, &[0.0, -80.0, -60.0, -100.0], 1e-4);
    }

    #[test]
    fn test_silence() {
        let out = db(&[0.0; 24], [2, 3, 4], &DbConfig::default());
        assert_close(&out, &[-100.0; 24], 1e-4);
    }

    #[test]
    fn test_empty_input() {
        assert!(db(&[], [1, 3, 0], &DbConfig::default()).is_empty());
    }

    const PEAK: DbConfig = DbConfig {
        reference: DbReference::Peak,
        amin: 1e-10,
        top_db: Some(80.0),
    };

    #[test]
    fn test_peak_reference() {
        // librosa.power_to_db([1, 0.1, 0, 2], ref=np.max)
        let power = [1.0, 0.1, 0.0, 2.0];
        let out = db(&power, [1, 1, 4], &PEAK);
        assert_close(&out, &[-3.0103, -13.0103, -80.0, 0.0], 1e-4);

        let config = DbConfig {
            top_db: None,
            ..PEAK
        };
        let out = db(&power, [1, 1, 4], &config);
        assert_close(&out, &[-3.0103, -13.0103, -103.0103, 0.0], 1e-4);
    }

    #[test]
    fn test_peak_reference_per_recording() {
        let out = db(&[1.0, 0.0, 1e-6, 0.0], [2, 1, 2], &PEAK);
        assert_close(&out, &[0.0, -80.0, 0.0, -40.0], 1e-4);
    }

    #[test]
    fn test_peak_per_recording_with_many_bins() {
        // Recordings of 2 bins x 2 frames with peaks of 10 and 0.001 in different places.
        let power = [1.0, 10.0, 0.1, 0.0, 1e-5, 0.0, 1e-3, 1e-4];
        let out = db(&power, [2, 2, 2], &PEAK);
        let expected = [-10.0, 0.0, -20.0, -80.0, -20.0, -70.0, 0.0, -10.0];
        assert_close(&out, &expected, 1e-4);
    }

    #[test]
    fn test_peak_reference_silence() {
        assert_close(&db(&[0.0; 24], [2, 3, 4], &PEAK), &[0.0; 24], 1e-4);
    }

    #[test]
    fn test_negative_reference_uses_absolute_value() {
        let config = DbConfig {
            reference: DbReference::Value(-10.0),
            ..Default::default()
        };
        let out = db(&[1.0, 0.1], [1, 1, 2], &config);
        assert_close(&out, &[-10.0, -20.0], 1e-4);
    }

    #[test]
    fn test_amplitude_to_db() {
        // librosa.amplitude_to_db([1, 0.1, 0, 2]) with ref 1, np.max and 2 (top_db=None)
        let amplitude = DeviceTensor::from_slice(&test_client(), &[1.0, 0.1, 0.0, 2.0], [1, 1, 4]);
        let amplitude_db = |config: &DbConfig| amplitude_to_db(&amplitude, config).to_vec();

        let default = DbConfig::amplitude();
        assert_close(
            &amplitude_db(&default),
            &[0.0, -20.0, -73.9794, 6.0206],
            1e-4,
        );
        let peak = DbConfig {
            reference: DbReference::Peak,
            ..DbConfig::amplitude()
        };
        assert_close(&amplitude_db(&peak), &[-6.0206, -26.0206, -80.0, 0.0], 1e-4);
        let unlimited = DbConfig {
            reference: DbReference::Value(2.0),
            top_db: None,
            ..DbConfig::amplitude()
        };
        let expected = [-6.0206, -26.0206, -106.0206, 0.0];
        assert_close(&amplitude_db(&unlimited), &expected, 1e-4);
    }

    fn panic_message(config: DbConfig) -> String {
        let panic = std::panic::catch_unwind(|| db(&[1.0], [1, 1, 1], &config)).unwrap_err();
        panic.downcast_ref::<String>().unwrap().clone()
    }

    #[test]
    fn test_rejects_bad_amin() {
        for amin in [0.0, -1.0, 1e-45, f32::INFINITY, f32::NAN] {
            let message = panic_message(DbConfig {
                amin,
                ..Default::default()
            });
            let expected = "device::power_to_db: amin must be a positive normal number";
            assert!(message.contains(expected), "{amin}: {message}");
        }
    }

    #[test]
    fn test_rejects_bad_reference() {
        for reference in [f32::INFINITY, f32::NAN] {
            let message = panic_message(DbConfig {
                reference: DbReference::Value(reference),
                ..Default::default()
            });
            let expected = "device::power_to_db: reference must be finite";
            assert!(message.contains(expected), "{reference}: {message}");
        }
    }

    #[test]
    #[should_panic(expected = "device::power_to_db: top_db must be >= 0")]
    fn test_rejects_negative_top_db() {
        let config = DbConfig {
            top_db: Some(-1.0),
            ..Default::default()
        };
        db(&[1.0], [1, 1, 1], &config);
    }

    #[test]
    #[should_panic(expected = "device::power_to_db: expected [batch, bins, frames]")]
    fn test_rejects_2d() {
        let power = DeviceTensor::from_slice(&test_client(), &[1.0; 6], [2, 3]);
        power_to_db(&power, &DbConfig::default());
    }

    #[test]
    fn test_amplitude_to_db_uses_absolute_value() {
        // librosa.amplitude_to_db([1, 0.1, -2])
        let amplitude = DeviceTensor::from_slice(&test_client(), &[1.0, 0.1, -2.0], [1, 1, 3]);
        let out = amplitude_to_db(&amplitude, &DbConfig::amplitude());
        assert_close(&out.to_vec(), &[0.0, -20.0, 6.0206], 1e-4);
    }
}
