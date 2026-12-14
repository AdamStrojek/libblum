use burn_tensor::{Device, Tensor, TensorData};
use libblum::burn::{DbConfig, MelConfig, MelSpectrogram, StftConfig, power_to_db};

fn main() {
    let device = Device::default();

    // A batch of two 1-second signals at 22.05 kHz, shape [batch, samples].
    let samples = 22_050;
    let data: Vec<f32> = (0..2 * samples)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i % samples) as f32 / 22_050.0).sin())
        .collect();
    let signals = Tensor::<2>::from_data(TensorData::new(data, [2, samples]), &device);

    // librosa defaults: n_fft 2048, hop 512, 128 Slaney-normalized mel bands.
    // The window and filterbank are prepared once and reused for every batch.
    let mel_spectrogram =
        MelSpectrogram::new(&device, &StftConfig::default(), &MelConfig::default());
    let mel = mel_spectrogram.compute(signals);

    // Decibels, limited to 80 dB below the peak of each recording.
    let log_mel = power_to_db(mel, &DbConfig::default());
    assert_eq!(log_mel.dims(), [2, 128, 44]);
}
