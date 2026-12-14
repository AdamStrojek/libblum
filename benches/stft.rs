//! STFT, inverse STFT and log-mel on the GPU, and the same STFT on one CPU thread with `rustfft`.
//!
//! Every input is 30 seconds of audio. Run with `cargo bench --bench stft`.

use std::{
    f32::consts::PI,
    hint::black_box,
    time::{Duration, Instant},
};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use cubecl::prelude::Client;
use libblum::{
    config::{DbConfig, MelConfig, PadMode, StftConfig},
    device::{DeviceTensor, MelSpectrogram, hann_window, istft, power_to_db, stft},
};
use rustfft::{FftPlanner, num_complex::Complex};

const SECONDS: usize = 30;

struct Case {
    sample_rate: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
}

const CASES: [Case; 3] = [
    Case {
        sample_rate: 16_000,
        n_fft: 400,
        hop_length: 160,
        n_mels: 80,
    },
    Case {
        sample_rate: 16_000,
        n_fft: 512,
        hop_length: 160,
        n_mels: 80,
    },
    Case {
        sample_rate: 22_050,
        n_fft: 2048,
        hop_length: 512,
        n_mels: 128,
    },
];

impl Case {
    fn signal(&self) -> Vec<f32> {
        (0..self.sample_rate * SECONDS)
            .map(|i| {
                let t = i as f32 / self.sample_rate as f32;
                (2.0 * PI * 440.0 * t).sin() + 0.1 * ((i * 7919) % 1009) as f32 / 1009.0
            })
            .collect()
    }

    fn stft_config(&self) -> StftConfig {
        StftConfig {
            n_fft: self.n_fft,
            hop_length: self.hop_length,
            pad_mode: PadMode::Reflect, // like the CPU version below
            ..Default::default()
        }
    }

    fn mel_spectrogram(&self, client: &Client) -> MelSpectrogram<f32> {
        let mel_config = MelConfig {
            sample_rate: self.sample_rate as f32,
            n_mels: self.n_mels,
            ..Default::default()
        };
        MelSpectrogram::new(client, &self.stft_config(), &mel_config)
    }

    fn id(&self) -> BenchmarkId {
        BenchmarkId::from_parameter(self.n_fft)
    }
}

/// Time of `iters` launches under continuous load. Waiting after every launch would let the GPU
/// clock down in between and make the results jump by several times.
fn time_gpu<O>(client: &Client, iters: u64, mut launch: impl FnMut() -> O) -> Duration {
    const LAUNCHES_PER_WAIT: u64 = 128;
    let wait = || pollster::block_on(client.sync()).expect("GPU work failed");

    let start = Instant::now();
    for i in 1..=iters {
        black_box(launch());
        if i % LAUNCHES_PER_WAIT == 0 {
            wait();
        }
    }
    wait();
    start.elapsed()
}

fn gpu(c: &mut Criterion) {
    let client = cubecl::Device::Wgpu(Default::default()).client();

    let mut group = c.benchmark_group("gpu_stft");
    for case in &CASES {
        let signal = case.signal();
        let signals = DeviceTensor::from_slice(&client, &signal, [1, signal.len()]);
        let window = hann_window::<f32>(&client, case.n_fft);
        let config = case.stft_config();
        group.bench_function(case.id(), |b| {
            b.iter_custom(|iters| time_gpu(&client, iters, || stft(&signals, &window, &config)))
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gpu_istft");
    for case in &CASES {
        let signal = case.signal();
        let signals = DeviceTensor::from_slice(&client, &signal, [1, signal.len()]);
        let window = hann_window::<f32>(&client, case.n_fft);
        let config = case.stft_config();
        let spectrum = stft(&signals, &window, &config);
        group.bench_function(case.id(), |b| {
            b.iter_custom(|iters| {
                time_gpu(&client, iters, || {
                    istft(&spectrum, &window, &config, Some(signal.len()))
                })
            })
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gpu_log_mel");
    for case in &CASES {
        let signal = case.signal();
        let signals = DeviceTensor::from_slice(&client, &signal, [1, signal.len()]);
        let mel = case.mel_spectrogram(&client);
        let db = DbConfig::default();
        group.bench_function(case.id(), |b| {
            b.iter_custom(|iters| {
                time_gpu(&client, iters, || power_to_db(&mel.compute(&signals), &db))
            })
        });
    }
    group.finish();
}

/// From samples in host memory to a log-mel spectrogram in host memory, one call at a time.
fn gpu_round_trip(c: &mut Criterion) {
    let client = cubecl::Device::Wgpu(Default::default()).client();

    let mut group = c.benchmark_group("gpu_log_mel_round_trip");
    for case in &CASES {
        let signal = case.signal();
        let mel = case.mel_spectrogram(&client);
        let db = DbConfig::default();
        group.bench_function(case.id(), |b| {
            b.iter(|| {
                let signals = DeviceTensor::from_slice(&client, &signal, [1, signal.len()]);
                power_to_db(&mel.compute(&signals), &db).to_vec()
            })
        });
    }
    group.finish();
}

fn cpu(c: &mut Criterion) {
    let mut group = c.benchmark_group("cpu_rustfft_stft");
    for case in &CASES {
        let signal = case.signal();
        let n_fft = case.n_fft;
        let window: Vec<f32> = (0..n_fft)
            .map(|i| (PI * i as f32 / n_fft as f32).sin().powi(2))
            .collect();
        let fft = FftPlanner::<f32>::new().plan_fft_forward(n_fft);
        let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        let mut frame = vec![Complex::default(); n_fft];

        group.bench_function(case.id(), |b| {
            b.iter(|| {
                let pad = n_fft / 2;
                let padded: Vec<f32> = signal[1..=pad]
                    .iter()
                    .rev()
                    .chain(&signal)
                    .chain(
                        signal[signal.len() - pad - 1..signal.len() - 1]
                            .iter()
                            .rev(),
                    )
                    .copied()
                    .collect();
                let mut spectrum = Vec::new();
                for samples in padded.windows(n_fft).step_by(case.hop_length) {
                    for ((z, x), w) in frame.iter_mut().zip(samples).zip(&window) {
                        *z = Complex::new(x * w, 0.0);
                    }
                    fft.process_with_scratch(&mut frame, &mut scratch);
                    spectrum.extend_from_slice(&frame[..n_fft / 2 + 1]);
                }
                black_box(spectrum)
            })
        });
    }
    group.finish();
}

criterion_group!(benches, gpu, gpu_round_trip, cpu);
criterion_main!(benches);
