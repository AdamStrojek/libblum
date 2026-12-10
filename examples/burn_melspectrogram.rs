use burn_tensor::{Device, Tensor, TensorData};
use libblum::burn::{MelConfig, StftConfig, melspectrogram};

fn main() {
    let device = Device::default();

    // A batch of two 1-second signals at 22.05 kHz, shape [batch, samples].
    let samples = 22_050;
    let data: Vec<f32> = (0..2 * samples)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i % samples) as f32 / 22_050.0).sin())
        .collect();
    let signals = Tensor::<2>::from_data(TensorData::new(data, [2, samples]), &device);

    // librosa defaults: n_fft 2048, hop 512, 128 Slaney-normalized mel bands.
    let mel = melspectrogram(signals, &StftConfig::default(), &MelConfig::default());
    assert_eq!(mel.dims(), [2, 128, 44]);
}
