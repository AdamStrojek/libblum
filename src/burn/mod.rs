//! Burn integration (feature `burn`): feature extraction on `burn_tensor::Tensor`s that live on a
//! CubeCL device, without copying through the host.

mod bridge;

use burn_tensor::Tensor;

pub use crate::config::{MelConfig, MelNorm, StftConfig};
use crate::device;
use bridge::{from_device, into_device};

/// Batched STFT with a Hann window. `signals` is `[batch, samples]`; returns the real and
/// imaginary parts, each `[batch, n_freqs, n_frames]`.
pub fn stft(signals: Tensor<2>, config: &StftConfig) -> (Tensor<3>, Tensor<3>) {
    let (input, ctx) = into_device(signals);
    let window = device::hann_window::<f32>(input.client(), config.n_fft);
    let out = device::stft(&input, &window, config);
    (from_device(out.real, &ctx), from_device(out.imag, &ctx))
}

/// Mel spectrogram (Hann window, power 2). `signals` is `[batch, samples]`; returns
/// `[batch, n_mels, n_frames]`.
pub fn melspectrogram(signals: Tensor<2>, stft: &StftConfig, mel: &MelConfig) -> Tensor<3> {
    let (input, ctx) = into_device(signals);
    from_device(device::melspectrogram(&input, stft, mel), &ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{self, DeviceTensor};
    use burn_tensor::{Device, TensorData};

    fn signals(batch: usize, samples: usize) -> Vec<f32> {
        (0..batch * samples)
            .map(|i| {
                let (b, t) = (i / samples, i % samples);
                (2.0 * core::f32::consts::PI * 440.0 * (b + 1) as f32 * t as f32 / 16_000.0).sin()
            })
            .collect()
    }

    fn mel_config() -> MelConfig {
        MelConfig {
            sample_rate: 16_000.0,
            n_mels: 40,
            ..Default::default()
        }
    }

    fn stft_config() -> StftConfig {
        StftConfig {
            n_fft: 512,
            hop_length: 128,
            ..Default::default()
        }
    }

    #[test]
    fn test_melspectrogram_matches_device() {
        let data = signals(2, 4096);
        let tensor =
            Tensor::<2>::from_data(TensorData::new(data.clone(), [2, 4096]), &Device::default());

        let mel = melspectrogram(tensor, &stft_config(), &mel_config());
        assert_eq!(mel.dims(), [2, 40, 33]);
        let actual: Vec<f32> = mel.into_data().try_to_vec::<f32>().unwrap();

        let client = crate::test_utils::test_client();
        let expected = device::melspectrogram(
            &DeviceTensor::from_slice(&client, &data, [2, 4096]),
            &stft_config(),
            &mel_config(),
        )
        .to_vec();
        crate::test_utils::assert_close(&actual, &expected, 0.0);
    }

    #[test]
    fn test_stft_shapes() {
        let tensor = Tensor::<2>::from_data(
            TensorData::new(signals(3, 1000), [3, 1000]),
            &Device::default(),
        );
        let config = StftConfig {
            n_fft: 256,
            hop_length: 64,
            ..Default::default()
        };
        let (real, imag) = stft(tensor, &config);
        assert_eq!(real.dims(), [3, 129, 16]);
        assert_eq!(imag.dims(), [3, 129, 16]);
    }

    #[test]
    fn test_non_contiguous_input() {
        let data = signals(2, 4096);
        let device = Device::default();
        let contiguous = Tensor::<2>::from_data(TensorData::new(data.clone(), [2, 4096]), &device);
        // Same values laid out as [4096, 2] and transposed back: a non-contiguous view.
        let transposed: Vec<f32> = (0..4096 * 2)
            .map(|i| data[(i % 2) * 4096 + i / 2])
            .collect();
        let view =
            Tensor::<2>::from_data(TensorData::new(transposed, [4096, 2]), &device).transpose();

        let a: Vec<f32> = melspectrogram(contiguous, &stft_config(), &mel_config())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b: Vec<f32> = melspectrogram(view, &stft_config(), &mel_config())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        crate::test_utils::assert_close(&a, &b, 0.0);
    }

    #[test]
    #[should_panic(expected = "libblum::burn: only f32 tensors are supported")]
    fn test_rejects_f16() {
        let tensor = Tensor::<2>::from_data(
            TensorData::new(signals(1, 1000), [1, 1000]),
            &Device::default(),
        )
        .cast(burn_tensor::FloatDType::F16);
        melspectrogram(tensor, &stft_config(), &mel_config());
    }

    #[test]
    fn test_autodiff_input() {
        let data = signals(2, 4096);
        let device = Device::default();
        let plain = Tensor::<2>::from_data(TensorData::new(data.clone(), [2, 4096]), &device);
        let tracked = Tensor::<2>::from_data(TensorData::new(data, [2, 4096]), &device).autodiff();
        assert!(tracked.is_autodiff());

        let expected: Vec<f32> = melspectrogram(plain, &stft_config(), &mel_config())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mel = melspectrogram(tracked, &stft_config(), &mel_config());
        assert!(
            mel.is_autodiff(),
            "output should stay on the autodiff device"
        );
        let actual: Vec<f32> = mel.into_data().try_to_vec::<f32>().unwrap();
        crate::test_utils::assert_close(&actual, &expected, 0.0);
    }
}
