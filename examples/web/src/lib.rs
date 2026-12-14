//! WebGPU smoke test: computes an STFT and a mel spectrogram in the browser and checks them.

use cubecl::wgpu::{RuntimeOptions, WebGpu, WgpuDevice, init_setup_async};
use libblum::{
    config::{MelConfig, StftConfig},
    device::{DeviceTensor, MelSpectrogram, hann_window, stft},
};
use wasm_bindgen::prelude::*;

/// Returns a one-line report starting with `OK` or `FAIL`.
#[wasm_bindgen]
pub async fn run() -> String {
    let device = WgpuDevice::default();
    init_setup_async::<WebGpu>(&device, RuntimeOptions::default()).await;
    let client = cubecl::Device::Wgpu(device).client();

    // STFT of a ramp against torch.stft(arange(80), 40, 16, window=hann_window(40)), first row.
    let ramp: Vec<f32> = (0..80).map(|x| x as f32).collect();
    let signals = DeviceTensor::from_slice(&client, &ramp, [1, 80]);
    let window = hann_window::<f32>(&client, 40);
    let config = StftConfig {
        n_fft: 40,
        win_length: None,
        hop_length: 16,
        center: true,
        onesided: true,
    };
    let real = stft(&signals, &window, &config).real.to_vec_async().await;
    let expected = [118.7762f32, 320.2438, 640.0, 959.9999, 1279.3949, 1460.2238];
    let stft_err = real[..6]
        .iter()
        .zip(expected)
        .fold(0.0f32, |m, (a, e)| m.max((a - e).abs()));

    // Mel spectrogram with librosa defaults on two 1-second 440 Hz tones.
    let samples = 22_050;
    let tone: Vec<f32> = (0..2 * samples)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i % samples) as f32 / 22_050.0).sin())
        .collect();
    let signals = DeviceTensor::from_slice(&client, &tone, [2, samples]);
    let mel = MelSpectrogram::<f32>::new(&client, &StftConfig::default(), &MelConfig::default())
        .compute(&signals);
    let shape = mel.shape().to_vec();
    let values = mel.to_vec_async().await;
    let finite = values.iter().all(|v| v.is_finite());
    let max = values.iter().fold(0.0f32, |m, v| m.max(*v));

    // The same through burn: a burn tensor on the WebGPU device.
    let burn_device = burn_tensor::Device::default();
    let tensor = burn_tensor::Tensor::<2>::from_data(
        burn_tensor::TensorData::new(tone, [2, samples]),
        &burn_device,
    );
    let burn_mel =
        libblum::burn::melspectrogram(tensor, &StftConfig::default(), &MelConfig::default());
    let burn_dims = burn_mel.dims();
    let burn_db = libblum::burn::power_to_db(burn_mel.clone(), &libblum::burn::DbConfig::default());
    let burn_values: Vec<f32> = burn_mel
        .into_data_async()
        .await
        .expect("read burn tensor")
        .try_to_vec::<f32>()
        .expect("f32 data");
    let burn_err = burn_values
        .iter()
        .zip(&values)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));

    // Decibels against the same formula on the CPU, with the peak taken per recording.
    let db_values: Vec<f32> = burn_db
        .into_data_async()
        .await
        .expect("read burn tensor")
        .try_to_vec::<f32>()
        .expect("f32 data");
    let per_recording = values.len() / 2;
    let db_err = values
        .chunks(per_recording)
        .zip(db_values.chunks(per_recording))
        .flat_map(|(power, db)| {
            let expected: Vec<f32> = power.iter().map(|p| 10.0 * p.max(1e-10).log10()).collect();
            let peak = expected.iter().fold(f32::MIN, |m, v| m.max(*v));
            expected
                .into_iter()
                .zip(db)
                .map(move |(e, a)| (a - e.max(peak - 80.0)).abs())
        })
        .fold(0.0f32, f32::max);

    let ok = stft_err < 1e-2
        && shape == [2, 128, 44]
        && finite
        && max > 0.0
        && burn_dims == [2, 128, 44]
        && burn_err == 0.0
        && db_values.len() == values.len()
        && db_err < 1e-2;
    format!(
        "{} stft_err={stft_err:e} mel_shape={shape:?} finite={finite} mel_max={max:e} burn_dims={burn_dims:?} burn_err={burn_err:e} db_err={db_err:e}",
        if ok { "OK" } else { "FAIL" }
    )
}
