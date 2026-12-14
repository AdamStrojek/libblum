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
cubecl = { version = "0.11.4", features = ["wgpu"] }
```

libblum uses the CubeCL `wgpu` runtime. On macOS it also enables `wgpu-msl` (Metal).
Use the same CubeCL version as libblum (0.11), so the `Client` types match.

## Layers

- **Device** (`libblum::device`): the core. Functions take and return `DeviceTensor<F>`, a
  contiguous buffer on a CubeCL device, so several steps (STFT → power → mel) chain without
  leaving the GPU. Signals are batched as `[batch, samples]`.
- **Host** (`libblum::{stft, filter, window, convert, ...}`): convenience wrappers that take
  `&[F]` and return `Vec<F>`, one signal at a time.
- **Burn** (`libblum::burn`, feature `burn`): the same features on `burn_tensor::Tensor`s on a
  CubeCL device (wgpu, CUDA, ...), with no copy through the host.

## Quick start

The host functions below take a CubeCL `Client` and are generic over a float type `F`.
They take host slices and returns host `Vec`s, with the shape as a separate `Vec<usize>`
(row-major). You can run the example below with `cargo run --example quickstart`.

```rust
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
```

## Device layer

Chain steps without leaving the GPU, and prepare the window and filterbank once with
`MelSpectrogram` when processing many batches:

```rust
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
```

Run it with `cargo run --example device_pipeline`.

## Burn

Enable the `burn` feature (built against burn 0.22):

```toml
[dependencies]
libblum = { git = "https://github.com/adamstrojek/libblum", features = ["burn"] }
burn-tensor = { version = "0.22.1", features = ["wgpu", "fusion"] }
```

```rust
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
```

`libblum::burn` also has `stft`, `istft`, `melspectrogram`, `power_spectrogram`,
`magnitude_spectrogram`, `amplitude_to_db`, `mfcc` and `fix_length` as plain functions.

Run it with `cargo run --example burn_melspectrogram --features burn`. Only `f32` tensors are
supported; the input may be non-contiguous. Tensors on an autodiff device are accepted and the
output stays on that device, but feature extraction is not differentiable (no gradient flows
back to the signal).

An edited STFT can be turned back into sound with `istft`, for example to remove high frequencies:

```rust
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
```

Run it with `cargo run --example burn_low_pass --features burn`.

## Web (WebGPU)

libblum builds for `wasm32-unknown-unknown` and runs on WebGPU in the browser. Two things differ
from native:

- initialize the device asynchronously before creating the client:
  `cubecl::wgpu::init_setup_async::<cubecl::wgpu::WebGpu>(&device, Default::default()).await`;
- read results with `DeviceTensor::to_vec_async().await` (or burn's `into_data_async`), because
  the browser cannot block on the GPU. The host functions (`stft`, `mel`, ...) block, so use the
  device or burn layer on the web.

[`examples/web`](examples/web) is a smoke test that runs the STFT, the mel spectrogram and the
burn path in the browser:

```sh
cd examples/web
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/release/libblum_web_smoke.wasm
# serve this directory over HTTP and open index.html in a browser with WebGPU
```

## librosa equivalents

Device functions take and return `[batch, ...]` tensors; `libblum::burn` has the same functions for
burn tensors, except where noted.

| librosa 1.0 | libblum | Remaining differences |
|---|---|---|
| `stft` | `device::stft`, `StftConfig` | real and imaginary parts are separate; windows: Hann, Hamming, Blackman or your own samples (device layer); padding: constant, reflect, edge |
| `istft` | `device::istft` | without `length`, the end of a signal that does not fill a whole hop is lost, as in librosa; pass `length` to keep it. Samples that the windows cover only with a weight close to zero are 0 |
| `feature.melspectrogram` | `device::melspectrogram`, `MelSpectrogram` | power 2 only |
| `filters.mel` | `device::mel_filterbank` (device only) | `norm` is Slaney or none |
| `power_to_db`, `amplitude_to_db` | `device::power_to_db`, `device::amplitude_to_db`, `DbConfig` | `ref` is a number or the peak |
| `feature.mfcc(S=...)` | `device::mfcc`, `MfccConfig` | orthonormal DCT-II only; takes a log-mel spectrogram |
| `util.fix_length` | `device::fix_length` | samples axis only, pads with zeros |
| `abs(stft)`, `abs(stft) ** 2` | `device::magnitude_spectrogram`, `device::power_spectrogram` | take an STFT; the burn versions take signals |

With `PadMode::Reflect`, the last frame can differ from librosa 1.0.1, which reflects too few samples
when that frame ends exactly at the end of the padded signal. libblum agrees with NumPy and
`torch.stft` there.

## Conventions

- **Layout.** Outputs are row-major. `stft` returns `[n_freqs, n_frames]` as two separate
  buffers (real and imaginary), and `mel` returns `[n_mels, 1 + n_fft / 2]`.
- **Window.** `StftConfig::window` is `Window::Hann` (the default), `Hamming` or `Blackman`. All are
  periodic, like `torch.hann_window` and `scipy.signal.get_window(..., fftbins=True)`. The device
  `stft` takes the samples of any window, for example from `device::window`.
- **Padding.** With `center` set, `StftConfig::pad_mode` decides what surrounds the signal:
  `PadMode::Constant` (zeros, the default, as in librosa), `Reflect` (as in `torch.stft` and
  librosa before 0.9) or `Edge` (the first and last sample repeated). The host `stft` always
  reflects.
- **Window length.** `StftConfig::win_length` sets a window shorter than `n_fft`; it is centred in
  the frame and surrounded by zeros, as in librosa. The default is `n_fft`. The host `stft` takes
  windows of exactly `n_fft` samples.
- **FFT sizes.** Even `n_fft` whose half is a product of 2, 3 and 5 (400, 480, 512, 2048, ...) are
  computed with an FFT, up to at least `n_fft = 4096`; the limit depends on the GPU's workgroup
  memory. Any other size also works, but uses a direct DFT that is many times slower.
- **Mel scale.** `MelFormula::Slaney` (the default, same as librosa) or `MelFormula::HTK`.
- **Defaults.** `StftConfig::default()` is `n_fft = 2048`, `hop_length = 512`, `center = true`,
  `onesided = true`, `win_length = n_fft`, a Hann window and zero padding. `MelConfig::default()`
  is `sample_rate = 22050`, `n_mels = 128`, `fmin = 0`, `fmax = sample_rate / 2`, Slaney mel scale
  and Slaney normalization, like `librosa.feature.melspectrogram`.
- **Decibels.** `power_to_db` and `amplitude_to_db` follow librosa and its defaults
  (`DbConfig::default()` for power, `DbConfig::amplitude()` for amplitude). `DbReference::Peak` is
  `ref=np.max`. As in librosa 1.0, the peak is that of each recording, so a batch gives the same
  result as separate calls. NaN input is not detected and usually comes out as the lowest level.
- **Fixed length.** `fix_length` appends zeros to short signals and cuts off the end of long ones,
  like `librosa.util.fix_length`.
- **Batched layout.** Device and burn functions return `[batch, n_freqs, n_frames]` for the
  STFT and `[batch, n_mels, n_frames]` for the mel spectrogram.
- **Host `mel`.** `filter::mel` keeps unnormalized triangles (`norm=None`); use
  `device::mel_filterbank` with `MelNorm::Slaney` for librosa's default.

## Performance

30 seconds of audio on an Apple M3 Pro:

| `n_fft` / hop / mel bands | STFT, data on the GPU | Log-mel, data on the GPU | Log-mel, host to host | STFT with `rustfft` |
|---|---|---|---|---|
| 400 / 160 / 80 | 0.16 ms | 0.91 ms | 3.0 ms | 7.4 ms |
| 512 / 160 / 80 | 0.18 ms | 1.04 ms | 3.5 ms | 3.2 ms |
| 2048 / 512 / 128 | 0.36 ms | 1.67 ms | 3.4 ms | 7.6 ms |

- **Data on the GPU:** the average when the GPU is kept busy, without any transfers. This is what
  you add to a pipeline whose input and output stay on the GPU.
- **Host to host:** one call at a time, including the upload of the samples and reading the result
  back. For a single STFT of data in host memory, the GPU gives little or no advantage over the CPU.
- **Inverse STFT,** data on the GPU: 0.31, 0.36 and 0.59 ms for the three sizes.
- **`rustfft`:** a complex FFT of every frame on one CPU thread, data in host memory.

The first call is slower, because kernels are compiled on first use. Measure on your machine with:

```sh
cargo bench --bench stft
```

## Testing

```sh
cargo test
```

The tests run on the wgpu runtime and **need a GPU adapter** (Vulkan, Metal or DX12).
Expected values in the tests come from PyTorch and librosa.

## License

[MIT](LICENSE) © Adam Strojek

Dependencies are limited to permissive licenses (`deny.toml`, checked in CI with
`cargo deny check licenses`). The only exceptions are two MPL-2.0 crates required by CubeCL and
burn (`buildid`, `colored`); MPL-2.0 applies to those crates' own files and does not require
opening the source of programs that use them.
