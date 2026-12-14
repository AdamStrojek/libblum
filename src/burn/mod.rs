//! Burn integration (feature `burn`): feature extraction on `burn_tensor::Tensor`s that live on a
//! CubeCL device, without copying through the host.

mod bridge;

use burn_tensor::{DType, Device, Tensor};

pub use crate::config::{
    DbConfig, DbReference, MelConfig, MelFormula, MelNorm, MfccConfig, PadMode, StftConfig, Window,
};
use crate::device;
use bridge::{Context, from_device, into_device};

/// Batched STFT. `signals` is `[batch, samples]`; returns the real and
/// imaginary parts, each `[batch, n_freqs, n_frames]`.
pub fn stft(signals: Tensor<2>, config: &StftConfig) -> (Tensor<3>, Tensor<3>) {
    let (out, ctx) = device_stft(signals, config);
    (from_device(out.real, &ctx), from_device(out.imag, &ctx))
}

/// Inverse STFT: `[batch, n_freqs, n_frames]` → `[batch, samples]`. `config` must be the one used
/// for [`stft`]. Pass the number of samples of the original signal as `length` to get all of it
/// back; see [`device::istft`].
pub fn istft(
    real: Tensor<3>,
    imag: Tensor<3>,
    config: &StftConfig,
    length: Option<usize>,
) -> Tensor<2> {
    let (real, ctx) = into_device(real);
    let (imag, _) = into_device(imag);
    let window = device::window::<f32>(real.client(), config.window, config.window_len());
    let spectrum = device::StftOutput { real, imag };
    from_device(device::istft(&spectrum, &window, config, length), &ctx)
}

/// Power spectrogram `re² + im²`. `signals` is `[batch, samples]`; returns
/// `[batch, n_freqs, n_frames]`.
pub fn power_spectrogram(signals: Tensor<2>, config: &StftConfig) -> Tensor<3> {
    let (out, ctx) = device_stft(signals, config);
    from_device(device::power_spectrogram(&out), &ctx)
}

/// Magnitude (amplitude) spectrogram. `signals` is `[batch, samples]`; returns
/// `[batch, n_freqs, n_frames]`.
pub fn magnitude_spectrogram(signals: Tensor<2>, config: &StftConfig) -> Tensor<3> {
    let (out, ctx) = device_stft(signals, config);
    from_device(device::magnitude_spectrogram(&out), &ctx)
}

fn device_stft(signals: Tensor<2>, config: &StftConfig) -> (device::StftOutput<f32>, Context) {
    let (input, ctx) = into_device(signals);
    let window = device::window::<f32>(input.client(), config.window, config.window_len());
    (device::stft(&input, &window, config), ctx)
}

/// Mel spectrogram (power 2). `signals` is `[batch, samples]`; returns
/// `[batch, n_mels, n_frames]`.
///
/// Builds the window and filterbank on every call; use [`MelSpectrogram`] to reuse them.
pub fn melspectrogram(signals: Tensor<2>, stft: &StftConfig, mel: &MelConfig) -> Tensor<3> {
    let (input, ctx) = into_device(signals);
    from_device(device::melspectrogram(&input, stft, mel), &ctx)
}

/// A mel spectrogram with its window and filterbank prepared once, for repeated use on
/// one device.
#[derive(Clone, Debug)]
pub struct MelSpectrogram {
    inner: device::MelSpectrogram<f32>,
}

impl MelSpectrogram {
    pub fn new(device: &Device, stft: &StftConfig, mel: &MelConfig) -> Self {
        // A burn device does not expose its CubeCL client, but a tensor on it does.
        // Explicitly f32, because the device's default float type may be another one.
        let (probe, _) = into_device(Tensor::<1>::zeros([1], (device, DType::F32)));
        Self {
            inner: device::MelSpectrogram::new(probe.client(), stft, mel),
        }
    }

    /// `[batch, samples]` → `[batch, n_mels, n_frames]`. `signals` must be on the device given
    /// to [`new`](Self::new).
    pub fn compute(&self, signals: Tensor<2>) -> Tensor<3> {
        let (input, ctx) = into_device(signals);
        from_device(self.inner.compute(&input), &ctx)
    }
}

/// Makes every signal exactly `length` samples long by appending zeros or cutting off the end.
/// `signals` is `[batch, samples]`; returns `[batch, length]`.
pub fn fix_length(signals: Tensor<2>, length: usize) -> Tensor<2> {
    let (input, ctx) = into_device(signals);
    from_device(device::fix_length(&input, length), &ctx)
}

/// Converts a power spectrogram `[batch, bins, frames]` to decibels. `top_db` is relative to the
/// maximum of each recording in the batch; see [`device::power_to_db`].
pub fn power_to_db(power: Tensor<3>, config: &DbConfig) -> Tensor<3> {
    let (input, ctx) = into_device(power);
    from_device(device::power_to_db(&input, config), &ctx)
}

/// Converts an amplitude spectrogram `[batch, bins, frames]` to decibels. Use it with
/// [`DbConfig::amplitude`]; see [`device::amplitude_to_db`].
pub fn amplitude_to_db(amplitude: Tensor<3>, config: &DbConfig) -> Tensor<3> {
    let (input, ctx) = into_device(amplitude);
    from_device(device::amplitude_to_db(&input, config), &ctx)
}

/// Mel-frequency cepstral coefficients of a log-mel spectrogram: `[batch, n_mels, frames]` →
/// `[batch, n_mfcc, frames]`; see [`device::mfcc`].
pub fn mfcc(log_mel: Tensor<3>, config: &MfccConfig) -> Tensor<3> {
    let (input, ctx) = into_device(log_mel);
    from_device(device::mfcc(&input, config), &ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{self, DeviceTensor};
    use burn_tensor::TensorData;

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

    fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn test_fix_length() {
        let input = Tensor::<2>::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &Device::default());
        let padded = fix_length(input.clone(), 5);
        assert_eq!(padded.dims(), [2, 5]);
        assert_eq!(read(padded), vec![1., 2., 3., 0., 0., 4., 5., 6., 0., 0.]);
        assert_eq!(read(fix_length(input, 2)), vec![1., 2., 4., 5.]);
    }

    #[test]
    fn test_fix_length_to_same_length_does_not_alias_input() {
        let input = Tensor::<2>::from_data([[1.0, 2.0, 3.0]], &Device::default());
        let same = fix_length(input.clone(), 3);
        assert_eq!(read(same * 2.0), vec![2., 4., 6.]);
        assert_eq!(read(input), vec![1., 2., 3.]);
    }

    #[test]
    fn test_prepared_mel_matches_function() {
        let device = Device::default();
        let tensor = Tensor::<2>::from_data(TensorData::new(signals(2, 4096), [2, 4096]), &device);
        let expected = read(melspectrogram(
            tensor.clone(),
            &stft_config(),
            &mel_config(),
        ));

        let prepared = MelSpectrogram::new(&device, &stft_config(), &mel_config());
        for _ in 0..2 {
            let mel = prepared.compute(tensor.clone());
            assert_eq!(mel.dims(), [2, 40, 33]);
            crate::test_utils::assert_close(&read(mel), &expected, 0.0);
        }
    }

    #[test]
    fn test_power_to_db_of_a_slice() {
        // The large last frame is sliced off, so it must not set the peak.
        let power = Tensor::<3>::from_data([[[1.0, 0.0, 1e6]]], &Device::default());
        let db = power_to_db(power.slice([0..1, 0..1, 0..2]), &DbConfig::default());
        assert_eq!(db.dims(), [1, 1, 2]);
        crate::test_utils::assert_close(&read(db), &[0.0, -80.0], 1e-4);
    }

    #[test]
    fn test_autodiff_input_stays_on_device() {
        let power = Tensor::<3>::from_data([[[1.0, 0.1]]], &Device::default()).autodiff();
        let db = power_to_db(power, &DbConfig::default());
        assert!(db.is_autodiff());
        crate::test_utils::assert_close(&read(db), &[0.0, -10.0], 1e-4);
    }

    #[test]
    fn test_spectrograms_match_device() {
        let data = signals(2, 4096);
        let tensor =
            Tensor::<2>::from_data(TensorData::new(data.clone(), [2, 4096]), &Device::default());
        let client = crate::test_utils::test_client();
        let config = stft_config();
        let spec = device::stft(
            &DeviceTensor::from_slice(&client, &data, [2, 4096]),
            &device::hann_window(&client, config.n_fft),
            &config,
        );

        let power = read(power_spectrogram(tensor.clone(), &config));
        assert_eq!(power, device::power_spectrogram(&spec).to_vec());

        let magnitude = magnitude_spectrogram(tensor, &config);
        assert_eq!(magnitude.dims(), [2, 257, 33]);
        let expected = device::magnitude_spectrogram(&spec);
        assert_eq!(read(magnitude.clone()), expected.to_vec());

        let db_config = DbConfig::amplitude();
        assert_eq!(
            read(amplitude_to_db(magnitude, &db_config)),
            device::amplitude_to_db(&expected, &db_config).to_vec()
        );
    }

    #[test]
    fn test_stft_uses_configured_window() {
        let data = signals(1, 4096);
        let tensor =
            Tensor::<2>::from_data(TensorData::new(data.clone(), [1, 4096]), &Device::default());
        let config = StftConfig {
            window: Window::Blackman,
            ..stft_config()
        };
        let client = crate::test_utils::test_client();
        let expected = device::stft(
            &DeviceTensor::from_slice(&client, &data, [1, 4096]),
            &device::window(&client, Window::Blackman, config.n_fft),
            &config,
        );
        assert_eq!(read(stft(tensor, &config).0), expected.real.to_vec());
    }

    #[test]
    fn test_mfcc_matches_device() {
        let log_mel = signals(2, 40 * 10);
        let tensor = Tensor::<3>::from_data(
            TensorData::new(log_mel.clone(), [2, 40, 10]),
            &Device::default(),
        );
        let out = mfcc(tensor, &MfccConfig::default());
        assert_eq!(out.dims(), [2, 20, 10]);
        let client = crate::test_utils::test_client();
        let expected = device::mfcc(
            &DeviceTensor::from_slice(&client, &log_mel, [2, 40, 10]),
            &MfccConfig::default(),
        );
        assert_eq!(read(out), expected.to_vec());
    }

    #[test]
    fn test_istft_round_trip() {
        let data = signals(2, 4000);
        let tensor =
            Tensor::<2>::from_data(TensorData::new(data.clone(), [2, 4000]), &Device::default());
        let config = StftConfig {
            window: Window::Hamming,
            win_length: Some(400),
            ..stft_config()
        };
        let (real, imag) = stft(tensor, &config);
        let out = istft(real, imag, &config, Some(4000));
        assert_eq!(out.dims(), [2, 4000]);
        crate::test_utils::assert_close(&read(out), &data, 2e-6);
    }

    #[test]
    fn test_istft_after_burn_ops() {
        let data = signals(1, 4000);
        let tensor =
            Tensor::<2>::from_data(TensorData::new(data.clone(), [1, 4000]), &Device::default());
        let (real, imag) = stft(tensor, &stft_config());
        let out = istft(real * 0.5, imag * 0.5, &stft_config(), Some(4000));
        let expected: Vec<f32> = data.iter().map(|x| 0.5 * x).collect();
        crate::test_utils::assert_close(&read(out), &expected, 2e-6);
    }
}
