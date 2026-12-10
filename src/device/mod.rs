//! Device layer: every function keeps its data on the CubeCL device.

mod mel;
mod tensor;
mod window;

pub use mel::mel_frequencies;
pub use tensor::DeviceTensor;
pub use window::hann_window;
