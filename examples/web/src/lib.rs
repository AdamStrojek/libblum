//! WebGPU smoke test: computes an STFT and a mel spectrogram in the browser and checks them.

use cubecl::wgpu::{RuntimeOptions, WebGpu, WgpuDevice, init_setup_async};
use libblum::{
    config::{DbConfig, DbReference, MelConfig, MfccConfig, PadMode, StftConfig},
    device::{
        DeviceTensor, MelSpectrogram, StftOutput, amplitude_to_db, fix_length, hann_window, istft,
        mfcc, stft,
    },
};
use wasm_bindgen::prelude::*;

/// Largest error of one frame against an f64 DFT, relative to the largest expected value.
async fn fft_error(client: &cubecl::prelude::Client, n_fft: usize) -> f32 {
    let frame: Vec<f32> = (0..n_fft)
        .map(|i| ((i * 7919) % 1009) as f32 / 1009.0 - 0.4)
        .collect();
    let window = hann_window::<f32>(client, n_fft);
    let config = StftConfig {
        n_fft,
        center: false,
        ..Default::default()
    };
    let signals = DeviceTensor::from_slice(client, &frame, [1, n_fft]);
    let out = stft(&signals, &window, &config);
    let (real, imag) = (out.real.to_vec_async().await, out.imag.to_vec_async().await);
    let window = window.to_vec_async().await;

    let (mut error, mut peak) = (0.0f64, 0.0f64);
    for (f, (re, im)) in real.iter().zip(&imag).enumerate() {
        let (mut ref_re, mut ref_im) = (0.0f64, 0.0f64);
        for (k, (x, w)) in frame.iter().zip(&window).enumerate() {
            let x = *x as f64 * *w as f64;
            let angle = -2.0 * std::f64::consts::PI * ((k * f) % n_fft) as f64 / n_fft as f64;
            ref_re += x * angle.cos();
            ref_im += x * angle.sin();
        }
        error = error
            .max((*re as f64 - ref_re).abs())
            .max((*im as f64 - ref_im).abs());
        peak = peak.max(ref_re.hypot(ref_im));
    }
    (error / peak) as f32
}

/// Largest difference from values computed with librosa and NumPy (see the tests of libblum).
async fn parity_error(client: &cubecl::prelude::Client) -> f32 {
    let mut pairs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

    let amplitude = DeviceTensor::from_slice(client, &[1.0, 0.1, 0.0, 2.0], [1, 1, 4]);
    let config = DbConfig {
        reference: DbReference::Peak,
        ..DbConfig::amplitude()
    };
    let db = amplitude_to_db(&amplitude, &config);
    pairs.push((db.to_vec_async().await, vec![-6.0206, -26.0206, -80.0, 0.0]));

    let signal = DeviceTensor::from_slice(client, &[1.0, 2.0, 3.0, 4.0], [2, 2]);
    pairs.push((
        fix_length(&signal, 3).to_vec_async().await,
        vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0],
    ));

    let noise: Vec<f32> = (0..20)
        .map(|i| ((i * 7919) % 1009) as f32 / 1009.0 - 0.4)
        .collect();
    let signals = DeviceTensor::from_slice(client, &noise, [1, 20]);
    for (pad_mode, first, last) in [
        (PadMode::Constant, 0.1444129, 0.1719399),
        (PadMode::Reflect, -0.1111741, 0.3216796),
        (PadMode::Edge, 0.3444129, 0.5935454),
    ] {
        let config = StftConfig {
            n_fft: 8,
            hop_length: 4,
            pad_mode,
            ..Default::default()
        };
        let window = hann_window::<f32>(client, 8);
        let real = stft(&signals, &window, &config).real.to_vec_async().await;
        pairs.push((vec![real[6], real[11]], vec![first, last]));
    }

    let log_mel: Vec<f32> = (0..24)
        .map(|i| ((7 * (i / 3) + 3 * (i % 3)) % 11) as f32 - 20.0)
        .collect();
    let log_mel = DeviceTensor::from_slice(client, &log_mel, [1, 8, 3]);
    let config = MfccConfig {
        n_mfcc: 2,
        lifter: 0.0,
    };
    pairs.push((
        mfcc(&log_mel, &config).to_vec_async().await,
        vec![-41.7193, -41.0122, -44.1942, -2.6155, 0.8846, 2.7789],
    ));

    max_difference(&pairs)
}

/// Largest difference between pairs of actual and expected values; infinite if a length differs or
/// a value is NaN.
fn max_difference(pairs: &[(Vec<f32>, Vec<f32>)]) -> f32 {
    let mut error = 0.0f32;
    for (actual, expected) in pairs {
        if actual.len() != expected.len() {
            return f32::INFINITY;
        }
        for (a, e) in actual.iter().zip(expected) {
            let difference = (a - e).abs();
            // NaN must not pass.
            error = if difference.is_nan() {
                f32::INFINITY
            } else {
                error.max(difference)
            };
        }
    }
    error
}

/// Largest error of STFT round trips, and of a modified spectrum against librosa.
async fn istft_error(client: &cubecl::prelude::Client) -> f32 {
    let mut pairs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

    let samples = 10_001;
    let noise: Vec<f32> = (0..samples)
        .map(|i| ((i * 7919) % 1009) as f32 / 1009.0 - 0.5)
        .collect();
    let signals = DeviceTensor::from_slice(client, &noise, [1, samples]);
    // 441 has no FFT and uses the direct transform.
    for (n_fft, hop_length) in [(400, 160), (2048, 512), (441, 110)] {
        let config = StftConfig {
            n_fft,
            hop_length,
            ..Default::default()
        };
        let window = hann_window::<f32>(client, n_fft);
        let spectrum = stft(&signals, &window, &config);
        let out = istft(&spectrum, &window, &config, Some(samples));
        pairs.push((out.to_vec_async().await, noise.clone()));
    }

    // librosa.istft(S, n_fft=8, hop_length=4)
    let part = |a: usize, b: usize| {
        let data: Vec<f32> = (0..20)
            .map(|i| ((a * (i / 4) + b * (i % 4)) % 7) as f32 - 3.0)
            .collect();
        DeviceTensor::from_slice(client, &data, [1, 5, 4])
    };
    let spectrum = StftOutput {
        real: part(5, 3),
        imag: part(3, 5),
    };
    let config = StftConfig {
        n_fft: 8,
        hop_length: 4,
        ..Default::default()
    };
    let out = istft(&spectrum, &hann_window::<f32>(client, 8), &config, None);
    let expected = vec![
        0.0, -2.668401, -0.875, 2.139806, 0.875, -0.505922, 0.0, -2.155838, 0.875, 0.660744, 0.0,
        -0.022673,
    ];
    pairs.push((out.to_vec_async().await, expected));

    max_difference(&pairs)
}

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
        hop_length: 16,
        center: true,
        onesided: true,
        pad_mode: PadMode::Reflect,
        ..Default::default()
    };
    let real = stft(&signals, &window, &config).real.to_vec_async().await;
    let expected = [118.7762f32, 320.2438, 640.0, 959.9999, 1279.3949, 1460.2238];
    let stft_err = real[..6]
        .iter()
        .zip(expected)
        .fold(0.0f32, |m, (a, e)| m.max((a - e).abs()));

    let mut fft_err = 0.0f32;
    for n_fft in [400, 2048] {
        fft_err = fft_err.max(fft_error(&client, n_fft).await);
    }

    let parity_err = parity_error(&client).await;
    let istft_err = istft_error(&client).await;

    // Mel spectrogram with librosa defaults on a loud and a quiet 1-second 440 Hz tone.
    let samples = 22_050;
    let tone: Vec<f32> = (0..2 * samples)
        .map(|i| {
            let gain = if i < samples { 1.0 } else { 0.001 };
            gain * (2.0 * std::f32::consts::PI * 440.0 * (i % samples) as f32 / 22_050.0).sin()
        })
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
        && fft_err < 1e-5
        && parity_err < 1e-3
        && istft_err < 1e-4
        && shape == [2, 128, 44]
        && finite
        && max > 0.0
        && burn_dims == [2, 128, 44]
        && burn_err == 0.0
        && db_values.len() == values.len()
        && db_err < 1e-2;
    format!(
        "{} stft_err={stft_err:e} fft_err={fft_err:e} parity_err={parity_err:e} istft_err={istft_err:e} mel_shape={shape:?} finite={finite} mel_max={max:e} burn_dims={burn_dims:?} burn_err={burn_err:e} db_err={db_err:e}",
        if ok { "OK" } else { "FAIL" }
    )
}
