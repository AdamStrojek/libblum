use libblum::{convert::MelFormula, filter::mel, stft::stft, window::hann_window};

fn main() {
    let client = cubecl::Device::Wgpu(Default::default()).client();

    // A toy signal; in practice: mono PCM samples as f32.
    let signal: Vec<f32> = (0..80).map(|x| x as f32).collect();

    let n_fft = 40;
    let hop_length = 16;

    // 1. Window (periodic Hann, like torch.hann_window).
    let window = hann_window::<f32>(&client, n_fft);

    // 2. STFT — like torch.stft(x, n_fft, hop_length, window=window, center=True, onesided=True).
    let (real, imag, shape) = stft::<f32>(
        &client, &signal, &window, n_fft, hop_length, /* centered */ true,
        /* one_sided */ true,
    );
    let [n_freqs, n_frames] = shape[..] else {
        unreachable!()
    };
    assert_eq!((n_freqs, n_frames), (21, 6));

    // Power spectrogram |X|^2 (on the host for now).
    let power: Vec<f32> = real.iter().zip(&imag).map(|(r, i)| r * r + i * i).collect();

    // 3. Mel filterbank — like librosa.filters.mel(sr=16000, n_fft=40, n_mels=10, fmax=8000, norm=None).
    let (weights, w_shape) = mel::<f32>(
        &client,
        16_000.0,
        n_fft as u32,
        /* n_mels */ 10,
        /* fmin */ 0.0,
        /* fmax */ Some(8_000.0),
        MelFormula::Slaney,
    );
    assert_eq!(w_shape, vec![10, n_freqs]);

    // Mel spectrogram = weights [n_mels, n_freqs] × power [n_freqs, n_frames].
    let _ = (power, weights);
}
