//! Configuration with librosa defaults.

pub use crate::convert::MelFormula;

/// Short-time Fourier transform parameters (`librosa.stft` defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct StftConfig {
    pub n_fft: usize,
    /// Length of the window, centred in the frame and surrounded by zeros when it is shorter
    /// than `n_fft`. `None` means `n_fft`.
    pub win_length: Option<usize>,
    pub hop_length: usize,
    /// Reflect-pad `n_fft / 2` samples on both sides so frames are centred.
    pub center: bool,
    /// Return only the `1 + n_fft / 2` non-negative frequencies.
    pub onesided: bool,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 2048,
            win_length: None,
            hop_length: 512,
            center: true,
            onesided: true,
        }
    }
}

impl StftConfig {
    /// `win_length`, or `n_fft` if it is not set.
    pub(crate) fn window_len(&self) -> usize {
        self.win_length.unwrap_or(self.n_fft)
    }
}

/// Normalization of mel filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MelNorm {
    /// Triangles peak at 1.
    None,
    /// Each triangle is divided by its width in Hz (librosa `norm="slaney"`).
    #[default]
    Slaney,
}

/// Mel filterbank parameters (`librosa.filters.mel` defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct MelConfig {
    pub sample_rate: f32,
    pub n_mels: usize,
    pub fmin: f32,
    /// Defaults to `sample_rate / 2`.
    pub fmax: Option<f32>,
    pub formula: MelFormula,
    pub norm: MelNorm,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 22_050.0,
            n_mels: 128,
            fmin: 0.0,
            fmax: None,
            formula: MelFormula::Slaney,
            norm: MelNorm::Slaney,
        }
    }
}

/// Decibel conversion parameters (`librosa.power_to_db` defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct DbConfig {
    /// The power that corresponds to 0 dB (`ref` in librosa).
    pub reference: f32,
    /// Smaller powers are raised to this value before taking the logarithm.
    pub amin: f32,
    /// Limits the output to this many decibels below the peak; `None` means no limit.
    pub top_db: Option<f32>,
}

impl Default for DbConfig {
    fn default() -> Self {
        Self {
            reference: 1.0,
            amin: 1e-10,
            top_db: Some(80.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stft_defaults() {
        let c = StftConfig::default();
        assert_eq!(c.n_fft, 2048);
        assert_eq!(c.win_length, None);
        assert_eq!(c.hop_length, 512);
        assert!(c.center);
        assert!(c.onesided);
    }

    #[test]
    fn test_mel_defaults() {
        let c = MelConfig::default();
        assert_eq!(c.sample_rate, 22_050.0);
        assert_eq!(c.n_mels, 128);
        assert_eq!(c.fmin, 0.0);
        assert_eq!(c.fmax, None);
        assert_eq!(c.formula, MelFormula::Slaney);
        assert_eq!(c.norm, MelNorm::Slaney);
    }

    #[test]
    fn test_db_defaults() {
        let c = DbConfig::default();
        assert_eq!(c.reference, 1.0);
        assert_eq!(c.amin, 1e-10);
        assert_eq!(c.top_db, Some(80.0));
    }
}
