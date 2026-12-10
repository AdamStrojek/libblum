# libblum

**GPU-accelerated audio analysis for Rust, built on [CubeCL](https://github.com/tracel-ai/cubecl) and designed for [Burn](https://github.com/tracel-ai/burn). It aims to be a librosa-style toolkit.**

![status: experimental](https://img.shields.io/badge/status-experimental%20%2F%20pre--alpha-orange)
![license: MIT](https://img.shields.io/badge/license-MIT-blue)

> ⚠️ libblum is an early prototype. The API will change. Do not use it in production yet.

## Why

Audio ML pipelines usually extract features (STFT, mel spectrograms, MFCC) on the CPU,
often through Python and librosa or torchaudio, and only then move the data to the
accelerator. libblum moves feature extraction onto the GPU as CubeCL kernels:

- it runs on the same device as your Burn model, without a round trip through NumPy or Python;
- it is portable across backends that CubeCL supports (wgpu/Vulkan, Metal, CUDA, ...);
- its results are numerically compatible with librosa and `torch.stft`, so models trained in
  Python can be served from Rust.

## Installation

libblum is not on crates.io yet. Add it as a git dependency:

```toml
[dependencies]
libblum = { git = "https://github.com/adamstrojek/libblum" }
cubecl = { git = "https://github.com/tracel-ai/cubecl.git", features = ["wgpu"] }
```

libblum uses the CubeCL `wgpu` runtime. On macOS it also enables `wgpu-msl` (Metal).
CubeCL comes from git, so use the same revision as libblum to avoid type mismatches.

## Quick start

Every public function is generic over a CubeCL `Runtime` `R` and a float type `F`.
It takes host slices and returns host `Vec`s, with the shape as a separate `Vec<usize>`
(row-major). You can run the example below with `cargo run --example quickstart`.

```rust
use cubecl::wgpu::WgpuRuntime;
use libblum::{
    convert::MelFormula,
    filter::mel,
    stft::stft,
    window::hann_window,
};

fn main() {
    let device = Default::default();

    // A toy signal; in practice: mono PCM samples as f32.
    let signal: Vec<f32> = (0..80).map(|x| x as f32).collect();

    let n_fft = 40;
    let hop_length = 16;

    // 1. Window (periodic Hann, like torch.hann_window).
    let window = hann_window::<WgpuRuntime, f32>(&device, n_fft);

    // 2. STFT — like torch.stft(x, n_fft, hop_length, window=window, center=True, onesided=True).
    let (real, imag, shape) = stft::<WgpuRuntime, f32>(
        &device, &signal, &window, n_fft, hop_length,
        /* centered */ true, /* one_sided */ true,
    );
    let [n_freqs, n_frames] = shape[..] else { unreachable!() };
    assert_eq!((n_freqs, n_frames), (21, 6));

    // Power spectrogram |X|^2 (on the host for now).
    let power: Vec<f32> = real.iter().zip(&imag).map(|(r, i)| r * r + i * i).collect();

    // 3. Mel filterbank — like librosa.filters.mel(sr=16000, n_fft=40, n_mels=10, fmax=8000, norm=None).
    let (weights, w_shape) = mel::<WgpuRuntime, f32>(
        &device, 16_000.0, n_fft as u32, /* n_mels */ 10,
        /* fmin */ 0.0, /* fmax */ Some(8_000.0), MelFormula::Slaney,
    );
    assert_eq!(w_shape, vec![10, n_freqs]);

    // Mel spectrogram = weights [n_mels, n_freqs] × power [n_freqs, n_frames].
    let _ = (power, weights);
}
```

## Conventions

- **Layout.** Outputs are row-major. `stft` returns `[n_freqs, n_frames]` as two separate
  buffers (real and imaginary), and `mel` returns `[n_mels, 1 + n_fft / 2]`.
- **Window.** `hann_window` is periodic (`sin²(πn/N)`), which matches `torch.hann_window` and
  `librosa`'s `fftbins=True`.
- **Padding.** `stft(centered = true)` reflect-pads `n_fft / 2` samples on each side, like
  `torch.stft(center=True, pad_mode="reflect")`.
- **Window length.** For now the window must be exactly `n_fft` samples long.
- **Mel scale.** `MelFormula::Slaney` (the default, same as librosa) or `MelFormula::HTK`.

## Testing

```sh
cargo test
```

The tests run on the wgpu runtime and **need a GPU adapter** (Vulkan, Metal or DX12).
Expected values in the tests come from PyTorch and librosa.

## License

[MIT](LICENSE) © Adam Strojek
