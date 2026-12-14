//! Configuration with librosa defaults.

use cubecl::prelude::*;

pub use crate::convert::MelFormula;

/// Window functions, all periodic (`scipy.signal.get_window` with `fftbins=True`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Window {
    #[default]
    Hann,
    Hamming,
    Blackman,
}

/// How a centred STFT continues the signal past its ends.
#[derive_cube_comptime]
#[derive(Default)]
pub enum PadMode {
    /// Zeros, the default of librosa.
    #[default]
    Constant,
    /// The signal mirrored around its first and last sample, the default of `torch.stft`.
    Reflect,
    /// The first and last sample repeated.
    Edge,
}

/// Short-time Fourier transform parameters (`librosa.stft` defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct StftConfig {
    pub n_fft: usize,
    /// Length of the window, centred in the frame and surrounded by zeros when it is shorter
    /// than `n_fft`. `None` means `n_fft`.
    pub win_length: Option<usize>,
    /// The window used where one is created from this configuration. `device::stft` takes the
    /// window's samples instead.
    pub window: Window,
    pub hop_length: usize,
    /// Pad `n_fft / 2` samples on both sides so frames are centred.
    pub center: bool,
    /// How to pad if `center` is set.
    pub pad_mode: PadMode,
    /// Return only the `1 + n_fft / 2` non-negative frequencies.
    pub onesided: bool,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 2048,
            win_length: None,
            window: Window::Hann,
            hop_length: 512,
            center: true,
            pad_mode: PadMode::Constant,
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

/// The level that corresponds to 0 dB (`ref` in librosa).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DbReference {
    /// A fixed level. Its sign is ignored.
    Value(f32),
    /// The maximum of each recording (`ref=np.max` in librosa).
    Peak,
}

/// Decibel conversion parameters. The default is that of `librosa.power_to_db`; see
/// [`DbConfig::amplitude`] for amplitudes.
#[derive(Clone, Debug, PartialEq)]
pub struct DbConfig {
    pub reference: DbReference,
    /// Smaller inputs are raised to this value before taking the logarithm.
    pub amin: f32,
    /// Limits the output to this many decibels below the peak; `None` means no limit.
    pub top_db: Option<f32>,
}

impl Default for DbConfig {
    fn default() -> Self {
        Self {
            reference: DbReference::Value(1.0),
            amin: 1e-10,
            top_db: Some(80.0),
        }
    }
}

impl DbConfig {
    /// Defaults of `librosa.amplitude_to_db`: like [`DbConfig::default`], but with `amin = 1e-5`.
    pub fn amplitude() -> Self {
        Self {
            amin: 1e-5,
            ..Default::default()
        }
    }
}

/// MFCC parameters (`librosa.feature.mfcc` defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct MfccConfig {
    /// Number of coefficients to keep.
    pub n_mfcc: usize,
    /// Cepstral liftering coefficient; 0 disables liftering.
    pub lifter: f32,
}

impl Default for MfccConfig {
    fn default() -> Self {
        Self {
            n_mfcc: 20,
            lifter: 0.0,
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
        assert_eq!(c.window, Window::Hann);
        assert_eq!(c.hop_length, 512);
        assert!(c.center);
        assert_eq!(c.pad_mode, PadMode::Constant);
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
        assert_eq!(c.reference, DbReference::Value(1.0));
        assert_eq!(c.amin, 1e-10);
        assert_eq!(c.top_db, Some(80.0));
    }

    #[test]
    fn test_amplitude_db_defaults() {
        let expected = DbConfig {
            amin: 1e-5,
            ..Default::default()
        };
        assert_eq!(DbConfig::amplitude(), expected);
    }

    #[test]
    fn test_mfcc_defaults() {
        let expected = MfccConfig {
            n_mfcc: 20,
            lifter: 0.0,
        };
        assert_eq!(MfccConfig::default(), expected);
    }
}
