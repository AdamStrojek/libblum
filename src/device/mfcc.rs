use core::f64::consts::PI;

use super::{DeviceTensor, apply_filterbank};
use crate::config::MfccConfig;

/// Mel-frequency cepstral coefficients of a log-mel spectrogram (like `librosa.feature.mfcc` with
/// `S` given): `[batch, n_mels, frames]` → `[batch, n_mfcc, frames]`.
///
/// `log_mel` is usually the result of [`power_to_db`](super::power_to_db). The transform is an
/// orthonormal DCT-II, the default of librosa.
pub fn mfcc(log_mel: &DeviceTensor<f32>, config: &MfccConfig) -> DeviceTensor<f32> {
    let MfccConfig { n_mfcc, lifter } = *config;
    let &[_, n_mels, _] = log_mel.shape() else {
        panic!(
            "device::mfcc: expected [batch, n_mels, frames], got {:?}",
            log_mel.shape()
        );
    };
    assert!(
        (1..=n_mels).contains(&n_mfcc),
        "device::mfcc: n_mfcc must be in 1..=n_mels (n_mels = {n_mels}), got {n_mfcc}"
    );
    assert!(
        lifter >= 0.0 && lifter.is_finite(),
        "device::mfcc: lifter must be >= 0 and finite, got {lifter}"
    );

    let matrix = dct_matrix(n_mfcc, n_mels, lifter as f64);
    let matrix = DeviceTensor::from_slice(log_mel.client(), &matrix, [n_mfcc, n_mels]);
    apply_filterbank(&matrix, log_mel)
}

/// Row-major `[n_mfcc, n_mels]` matrix of the orthonormal DCT-II, with liftering applied.
fn dct_matrix(n_mfcc: usize, n_mels: usize, lifter: f64) -> Vec<f32> {
    let mut matrix = Vec::with_capacity(n_mfcc * n_mels);
    for k in 0..n_mfcc {
        let norm = if k == 0 { 1.0 } else { 2.0 };
        let mut scale = (norm / n_mels as f64).sqrt();
        if lifter > 0.0 {
            scale *= 1.0 + lifter / 2.0 * (PI * (k + 1) as f64 / lifter).sin();
        }
        for m in 0..n_mels {
            let angle = PI * (k * (2 * m + 1)) as f64 / (2 * n_mels) as f64;
            matrix.push((scale * angle.cos()) as f32);
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, test_client};

    /// `S[m, t] = (7m + 3t) mod 11 - 20`, shape `[1, 8, 3]`.
    fn log_mel() -> DeviceTensor<f32> {
        let data: Vec<f32> = (0..24)
            .map(|i| ((7 * (i / 3) + 3 * (i % 3)) % 11) as f32 - 20.0)
            .collect();
        DeviceTensor::from_slice(&test_client(), &data, [1, 8, 3])
    }

    fn config(n_mfcc: usize, lifter: f32) -> MfccConfig {
        MfccConfig { n_mfcc, lifter }
    }

    #[test]
    fn test_matches_librosa() {
        // librosa.feature.mfcc(S=S, n_mfcc=4)
        let out = mfcc(&log_mel(), &config(4, 0.0));
        assert_eq!(out.shape(), &[1, 4, 3]);
        let expected = [
            -41.7193, -41.0122, -44.1942, -2.6155, 0.8846, 2.7789, -2.9766, 0.0, -2.1048, -3.4851,
            -1.5025, 1.088,
        ];
        assert_close(&out.to_vec(), &expected, 1e-4);
    }

    #[test]
    fn test_lifter_matches_librosa() {
        // librosa.feature.mfcc(S=S, n_mfcc=4, lifter=22)
        let out = mfcc(&log_mel(), &config(4, 22.0));
        let expected = [
            -107.0293, -105.2153, -113.3785, -10.721, 3.6261, 11.3907, -16.5782, 0.0, -11.7226,
            -24.2113, -10.4378, 7.5582,
        ];
        assert_close(&out.to_vec(), &expected, 1e-4);
    }

    #[test]
    fn test_batch_rows_are_independent() {
        let single = log_mel().to_vec();
        let doubled: Vec<f32> = single.iter().map(|x| 2.0 * x).collect();
        let batch =
            DeviceTensor::from_slice(&test_client(), &[single, doubled].concat(), [2, 8, 3]);
        let out = mfcc(&batch, &config(4, 0.0)).to_vec();
        let expected = mfcc(&log_mel(), &config(4, 0.0)).to_vec();
        assert_close(&out[..12], &expected, 1e-4);
        let expected: Vec<f32> = expected.iter().map(|x| 2.0 * x).collect();
        assert_close(&out[12..], &expected, 1e-4);
    }

    #[test]
    #[should_panic(expected = "device::mfcc: n_mfcc must be in 1..=n_mels")]
    fn test_rejects_zero_n_mfcc() {
        mfcc(&log_mel(), &config(0, 0.0));
    }

    #[test]
    #[should_panic(expected = "device::mfcc: n_mfcc must be in 1..=n_mels")]
    fn test_rejects_n_mfcc_above_n_mels() {
        mfcc(&log_mel(), &config(9, 0.0));
    }

    #[test]
    #[should_panic(expected = "device::mfcc: lifter must be >= 0")]
    fn test_rejects_negative_lifter() {
        mfcc(&log_mel(), &config(4, -1.0));
    }

    #[test]
    #[should_panic(expected = "device::mfcc: expected [batch, n_mels, frames]")]
    fn test_rejects_2d() {
        mfcc(&log_mel().reshape([8, 3]), &config(4, 0.0));
    }
}
