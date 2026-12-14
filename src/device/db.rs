use cubecl::prelude::*;

use super::DeviceTensor;
use crate::{config::DbConfig, util::cube_count_and_dim_1d};

/// `10 · (log10(max(x, amin)) − log10(reference))`
#[cube(launch_unchecked)]
fn db_kernel(power: &[f32], output: &mut [f32], amin: f32, log_reference: f32) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let log10 = f32::ln(max(power[ABSOLUTE_POS], amin)) / core::f32::consts::LN_10;
    output[ABSOLUTE_POS] = 10.0 * (log10 - log_reference);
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

/// Raises every value to at least `top_db` below the peak of its recording.
#[cube(launch_unchecked)]
fn top_db_kernel(db: &mut [f32], peaks: &[f32], per_recording: u32, top_db: f32) {
    if ABSOLUTE_POS >= db.len() {
        terminate!();
    }
    let floor = peaks[ABSOLUTE_POS / per_recording as usize] - top_db;
    db[ABSOLUTE_POS] = max(db[ABSOLUTE_POS], floor);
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

/// Converts a power spectrogram `[batch, bins, frames]` to decibels (like
/// `librosa.power_to_db`); the shape stays the same.
///
/// With `top_db` set, values are limited to `top_db` below the maximum of *their recording*, so
/// a batch gives the same result as separate calls. librosa uses the maximum of the whole array.
pub fn power_to_db(power: &DeviceTensor<f32>, config: &DbConfig) -> DeviceTensor<f32> {
    let DbConfig {
        reference,
        amin,
        top_db,
    } = *config;
    assert!(
        amin > 0.0,
        "device::power_to_db: amin must be > 0, got {amin}"
    );
    let &[batch, bins, frames] = power.shape() else {
        panic!(
            "device::power_to_db: expected [batch, bins, frames], got {:?}",
            power.shape()
        );
    };
    if let Some(top_db) = top_db {
        assert!(
            top_db >= 0.0,
            "device::power_to_db: top_db must be >= 0, got {top_db}"
        );
    }

    let client = power.client();
    let db = DeviceTensor::<f32>::empty(client, power.shape());
    if db.is_empty() {
        return db;
    }
    let (count, dim) = cube_count_and_dim_1d(db.len());
    unsafe {
        db_kernel::launch_unchecked(
            client,
            count.clone(),
            dim,
            power.buffer_arg(),
            db.buffer_arg(),
            amin,
            reference.max(amin).log10(),
        );
    }

    if let Some(top_db) = top_db {
        // Two steps, so that no single GPU thread scans a whole recording.
        let peaks = row_max(&row_max(&db, batch * bins), batch);
        unsafe {
            top_db_kernel::launch_unchecked(
                client,
                count,
                dim,
                db.buffer_arg(),
                peaks.buffer_arg(),
                (bins * frames) as u32,
                top_db,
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
            reference: 0.1,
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

    #[test]
    #[should_panic(expected = "device::power_to_db: amin must be > 0")]
    fn test_rejects_zero_amin() {
        let config = DbConfig {
            amin: 0.0,
            ..Default::default()
        };
        db(&[1.0], [1, 1, 1], &config);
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
}
