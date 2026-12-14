//! Device layer: every function keeps its data on the CubeCL device.

mod db;
mod fft;
mod istft;
mod length;
mod mel;
mod mfcc;
mod spectrogram;
mod stft;
mod tensor;
mod window;

pub use db::{amplitude_to_db, power_to_db};
pub use istft::istft;
pub use length::fix_length;
pub use mel::{mel_filterbank, mel_frequencies};
pub use mfcc::mfcc;
pub use spectrogram::{
    MelSpectrogram, apply_filterbank, magnitude_spectrogram, melspectrogram, power_spectrogram,
};
pub(crate) use stft::PreparedStft;
pub use stft::{StftOutput, stft};
pub use tensor::DeviceTensor;
pub use window::{hann_window, window};
