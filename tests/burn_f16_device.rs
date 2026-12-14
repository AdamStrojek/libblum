//! Separate test binary, because `Device::configure` changes the device for the whole process.
#![cfg(feature = "burn")]

use burn_tensor::{DType, Device, DeviceConfig, FloatDType, Tensor};
use libblum::burn::{MelConfig, MelSpectrogram, StftConfig, melspectrogram};

#[test]
fn test_prepared_mel_on_device_with_f16_default() {
    let mut device = Device::default();
    device
        .configure(DeviceConfig::default().float_dtype(FloatDType::F16))
        .unwrap();
    let (stft, mel) = (StftConfig::default(), MelConfig::default());
    let signals = Tensor::<2>::ones([1, 4096], (&device, DType::F32));

    let prepared = MelSpectrogram::new(&device, &stft, &mel).compute(signals.clone());
    let expected = melspectrogram(signals, &stft, &mel);
    assert_eq!(
        prepared.into_data().try_to_vec::<f32>().unwrap(),
        expected.into_data().try_to_vec::<f32>().unwrap()
    );
}
