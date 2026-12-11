use libblum::{
    config::{MelConfig, StftConfig},
    device::{
        DeviceTensor, MelSpectrogram, apply_filterbank, hann_window, power_spectrogram, stft,
    },
};

fn main() {
    let client = cubecl::Device::Wgpu(Default::default()).client();

    // Upload a batch of three 1-second signals once: [batch, samples].
    let samples = 22_050;
    let data: Vec<f32> = (0..3 * samples)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i % samples) as f32 / 22_050.0).sin())
        .collect();
    let signals = DeviceTensor::from_slice(&client, &data, [3, samples]);

    let stft_config = StftConfig::default();
    let mel_config = MelConfig::default();

    // Step by step: every intermediate result stays on the GPU.
    let window = hann_window::<f32>(&client, stft_config.n_fft);
    let spec = stft(&signals, &window, &stft_config); // [3, 1025, 44] real + imag
    let power = power_spectrogram(&spec); // [3, 1025, 44]
    let prepared = MelSpectrogram::<f32>::new(&client, &stft_config, &mel_config);
    let mel = apply_filterbank(prepared.filterbank(), &power); // [3, 128, 44]
    assert_eq!(mel.shape(), &[3, 128, 44]);

    // Or in one call, reusing the prepared window and filterbank for every batch.
    let mel_again = prepared.compute(&signals);
    assert_eq!(mel_again.to_vec(), mel.to_vec()); // read back to the host only at the end
}
