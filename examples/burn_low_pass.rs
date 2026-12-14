use burn_tensor::{Device, Tensor, TensorData};
use libblum::burn::{StftConfig, istft, stft};

fn main() {
    let device = Device::default();

    // One second at 16 kHz: a 440 Hz tone with a 5 kHz whistle on top.
    let samples = 16_000;
    let tone = |freq: f32, i: usize| (2.0 * std::f32::consts::PI * freq * i as f32 / 16e3).sin();
    let data: Vec<f32> = (0..samples)
        .map(|i| tone(440.0, i) + 0.5 * tone(5_000.0, i))
        .collect();
    let signal = Tensor::<2>::from_data(TensorData::new(data, [1, samples]), &device);

    // Remove everything above 2 kHz. The data stays on the GPU the whole time.
    let config = StftConfig {
        n_fft: 512,
        hop_length: 128,
        ..Default::default()
    };
    let (real, imag) = stft(signal, &config); // [1, 257, 126] each
    let keep = 2_000 * config.n_fft / 16_000;
    let low_pass = |part: Tensor<3>| {
        let [batch, freqs, frames] = part.dims();
        let zeros = Tensor::zeros([batch, freqs - keep, frames], &device);
        Tensor::cat(vec![part.slice([0..batch, 0..keep, 0..frames]), zeros], 1)
    };
    let filtered = istft(low_pass(real), low_pass(imag), &config, Some(samples));
    assert_eq!(filtered.dims(), [1, samples]);

    // Only the 440 Hz tone is left (away from the ends of the signal).
    let filtered: Vec<f32> = filtered.into_data().try_to_vec::<f32>().unwrap();
    for (i, sample) in filtered.iter().enumerate().take(15_000).skip(1_000) {
        assert!((sample - tone(440.0, i)).abs() < 1e-2);
    }
}
