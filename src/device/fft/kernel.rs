use cubecl::prelude::*;

use super::FftPlan;
use crate::{device::DeviceTensor, util::cube_count_spilled};

/// Upper bound for units per cube. WebGPU guarantees at least 256.
const MAX_UNITS: usize = 256;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Complex<F: Float> {
    re: F,
    im: F,
}

/// Lets kernels copy a `Complex` out of a `Sequence`.
impl<F: Float> DerefExpand for ComplexExpand<F> {
    type Target = Self;

    fn __expand_deref_method(&self, _scope: &Scope) -> Self {
        *self
    }
}

#[cube]
impl<F: Float> Complex<F> {
    fn new(re: F, im: F) -> Self {
        Complex::<F> { re, im }
    }

    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    fn scale(self, factor: f32) -> Self {
        let factor = F::cast_from(factor);
        Self::new(self.re * factor, self.im * factor)
    }

    /// Multiplies by `-i`.
    fn rotate(self) -> Self {
        Self::new(self.im, -self.re)
    }
}

/// `exp(-2πik / n_fft)` from the table made by [`FftPlan::twiddles`].
#[cube]
fn twiddle<F: Float>(twiddles: &[f32], k: usize, #[comptime] n_fft: usize) -> Complex<F> {
    Complex::<F>::new(F::cast_from(twiddles[k]), F::cast_from(twiddles[n_fft + k]))
}

/// Where packed sample `j` goes so that the stages can run in place (mixed-radix digit reversal).
#[cube]
fn digit_reverse(j: usize, #[comptime] radices: Vec<usize>) -> usize {
    let mut rest = j;
    let mut position = 0usize;
    #[unroll]
    for s in 0..comptime!(radices.len()) {
        // The last stage's radix splits the input first.
        let index = comptime!(radices.len() - 1 - s);
        let radix = comptime!(radices[index]);
        let stride = comptime!(radices[..index].iter().product::<usize>());
        position += (rest % radix) * stride;
        rest /= radix;
    }
    position
}

/// One stage: every unit computes its share of the `radix`-point butterflies, in place.
/// `len` is the product of the radices of the earlier stages.
#[cube]
fn stage<F: Float>(
    re: &mut Shared<[F]>,
    im: &mut Shared<[F]>,
    twiddles: &[f32],
    #[comptime] n_fft: usize,
    #[comptime] radix: usize,
    #[comptime] len: usize,
    #[comptime] units: usize,
) {
    let butterflies = comptime!(n_fft / 2 / radix);
    let twiddle_step = comptime!(n_fft / (len * radix));

    let mut b = UNIT_POS as usize;
    while b < butterflies {
        let j = b % len;
        let first = (b / len) * comptime!(len * radix) + j;

        let mut z = Sequence::<Complex<F>>::new();
        #[unroll]
        for q in 0..radix {
            let at = first + comptime!(q * len);
            let value = Complex::<F>::new(re[at], im[at]);
            if comptime!(q == 0 || len == 1) {
                z.push(value);
            } else {
                let w = twiddle::<F>(twiddles, j * comptime!(q * twiddle_step), n_fft);
                z.push(value.mul(w));
            }
        }

        let out = butterfly::<F>(z, radix);
        #[unroll]
        for q in 0..radix {
            let at = first + comptime!(q * len);
            let value = out[q];
            re[at] = value.re;
            im[at] = value.im;
        }
        b += units;
    }
}

/// A `radix`-point DFT.
#[cube]
fn butterfly<F: Float>(z: Sequence<Complex<F>>, #[comptime] radix: usize) -> Sequence<Complex<F>> {
    let mut out = Sequence::<Complex<F>>::new();
    if comptime!(radix == 2) {
        out.push(z[0].add(z[1]));
        out.push(z[0].sub(z[1]));
    } else if comptime!(radix == 3) {
        let sum = z[1].add(z[2]);
        let diff = z[1]
            .sub(z[2])
            .rotate()
            .scale(comptime!((core::f64::consts::PI / 3.0).sin() as f32));
        let middle = z[0].sub(sum.scale(0.5_f32));
        out.push(z[0].add(sum));
        out.push(middle.add(diff));
        out.push(middle.sub(diff));
    } else if comptime!(radix == 4) {
        let (even_sum, even_diff) = (z[0].add(z[2]), z[0].sub(z[2]));
        let (odd_sum, odd_diff) = (z[1].add(z[3]), z[1].sub(z[3]).rotate());
        out.push(even_sum.add(odd_sum));
        out.push(even_diff.add(odd_diff));
        out.push(even_sum.sub(odd_sum));
        out.push(even_diff.sub(odd_diff));
    } else {
        let c1 = comptime!((0.4 * core::f64::consts::PI).cos() as f32);
        let c2 = comptime!((0.8 * core::f64::consts::PI).cos() as f32);
        let s1 = comptime!((0.4 * core::f64::consts::PI).sin() as f32);
        let s2 = comptime!((0.8 * core::f64::consts::PI).sin() as f32);
        let (outer_sum, outer_diff) = (z[1].add(z[4]), z[1].sub(z[4]).rotate());
        let (inner_sum, inner_diff) = (z[2].add(z[3]), z[2].sub(z[3]).rotate());
        let a1 = z[0].add(outer_sum.scale(c1)).add(inner_sum.scale(c2));
        let a2 = z[0].add(outer_sum.scale(c2)).add(inner_sum.scale(c1));
        let b1 = outer_diff.scale(s1).add(inner_diff.scale(s2));
        let b2 = outer_diff.scale(s2).sub(inner_diff.scale(s1));
        out.push(z[0].add(outer_sum).add(inner_sum));
        out.push(a1.add(b1));
        out.push(a2.add(b2));
        out.push(a2.sub(b2));
        out.push(a1.sub(b1));
    }
    out
}

/// The forward FFT of `n_fft / 2` complex numbers stored in digit-reversed order, in place.
#[cube]
fn all_stages<F: Float>(
    re: &mut Shared<[F]>,
    im: &mut Shared<[F]>,
    twiddles: &[f32],
    #[comptime] n_fft: usize,
    #[comptime] radices: Vec<usize>,
    #[comptime] units: usize,
) {
    #[unroll]
    for s in 0..comptime!(radices.len()) {
        stage::<F>(
            re,
            im,
            twiddles,
            n_fft,
            comptime!(radices[s]),
            comptime!(radices[..s].iter().product::<usize>()),
            units,
        );
        sync_cube();
    }
}

/// Every cube transforms one windowed frame in shared memory.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn fft_stft_kernel<F: Float>(
    input: &[F],
    window: &[F],
    twiddles: &[f32],
    real: &mut [F],
    imag: &mut [F],
    batch: u32,
    n_frames: u32,
    hop_length: u32,
    samples: u32,
    #[comptime] n_fft: usize,
    #[comptime] radices: Vec<usize>,
    #[comptime] onesided: bool,
    #[comptime] units: usize,
) {
    let n_frames = n_frames as usize;
    if CUBE_POS >= batch as usize * n_frames {
        terminate!();
    }
    let half = comptime!(n_fft / 2);
    let b = CUBE_POS / n_frames;
    let t = CUBE_POS % n_frames;
    let start = b * samples as usize + t * hop_length as usize;

    let mut re = Shared::<[F]>::new_slice(half);
    let mut im = Shared::<[F]>::new_slice(half);

    // Even samples become the real parts, odd samples the imaginary parts.
    let mut j = UNIT_POS as usize;
    while j < half {
        let position = digit_reverse(j, comptime!(radices.clone()));
        re[position] = input[start + 2 * j] * window[2 * j];
        im[position] = input[start + 2 * j + 1] * window[2 * j + 1];
        j += units;
    }
    sync_cube();

    all_stages::<F>(&mut re, &mut im, twiddles, n_fft, radices, units);

    // Separate the spectra of the even and odd samples and combine them.
    let n_freqs = comptime!(if onesided { n_fft / 2 + 1 } else { n_fft });
    let offset = b * n_freqs * n_frames + t;
    let mut k = UNIT_POS as usize;
    while k <= half {
        let (at, mirrored) = (k % half, (half - k) % half);
        let z = Complex::<F>::new(re[at], im[at]);
        let z_conj = Complex::<F>::new(re[mirrored], -im[mirrored]);
        let even = z.add(z_conj);
        let odd = z.sub(z_conj).rotate();
        let x = even
            .add(odd.mul(twiddle::<F>(twiddles, k, n_fft)))
            .scale(0.5_f32);

        real[offset + k * n_frames] = x.re;
        imag[offset + k * n_frames] = x.im;
        // Not collapsed: only the outer condition is known at compile time.
        #[allow(clippy::collapsible_if)]
        if comptime!(!onesided) {
            if k > 0 && k < half {
                let mirror = offset + (n_fft - k) * n_frames;
                real[mirror] = x.re;
                imag[mirror] = -x.im;
            }
        }
        k += units;
    }
}

/// Every cube turns the spectrum of one frame back into samples and applies the window.
///
/// The inverse FFT is computed as the forward FFT of the conjugate.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn inverse_fft_kernel<F: Float>(
    real: &[F],
    imag: &[F],
    window: &[F],
    twiddles: &[f32],
    frames: &mut [F],
    batch: u32,
    n_freqs: u32,
    n_frames: u32,
    #[comptime] n_fft: usize,
    #[comptime] radices: Vec<usize>,
    #[comptime] units: usize,
) {
    let n_frames = n_frames as usize;
    if CUBE_POS >= batch as usize * n_frames {
        terminate!();
    }
    let half = comptime!(n_fft / 2);
    let b = CUBE_POS / n_frames;
    let t = CUBE_POS % n_frames;
    let offset = b * n_freqs as usize * n_frames + t;

    let mut re = Shared::<[F]>::new_slice(half);
    let mut im = Shared::<[F]>::new_slice(half);

    // Combine the bins into the spectrum of even samples + i * odd samples.
    let mut k = UNIT_POS as usize;
    while k < half {
        let (at, mirrored) = (offset + k * n_frames, offset + (half - k) * n_frames);
        // The first and last bin of a real signal have no imaginary part; ignore it if present.
        let inner = k > 0;
        let x = Complex::<F>::new(real[at], select(inner, imag[at], F::new(0.0_f32)));
        let mirrored_im = select(inner, imag[mirrored], F::new(0.0_f32));
        let x_conj = Complex::<F>::new(real[mirrored], -mirrored_im);
        let even = x.add(x_conj);
        let w = twiddle::<F>(twiddles, k, n_fft);
        let odd = x.sub(x_conj).mul(Complex::<F>::new(w.re, -w.im));

        // conj(even + i * odd)
        let position = digit_reverse(k, comptime!(radices.clone()));
        re[position] = even.re - odd.im;
        im[position] = -(even.im + odd.re);
        k += units;
    }
    sync_cube();

    all_stages::<F>(&mut re, &mut im, twiddles, n_fft, radices, units);

    let scale = F::new(1.0_f32) / F::cast_from(n_fft);
    let frame = CUBE_POS * n_fft;
    let mut j = UNIT_POS as usize;
    while j < half {
        frames[frame + 2 * j] = re[j] * scale * window[2 * j];
        frames[frame + 2 * j + 1] = -im[j] * scale * window[2 * j + 1];
        j += units;
    }
}

/// Position of the frames in the input, and the output layout.
pub(crate) struct FrameLayout {
    pub batch: usize,
    pub n_frames: usize,
    pub hop_length: usize,
    /// Samples per signal in `input`.
    pub samples: usize,
    pub onesided: bool,
}

/// Writes the STFT of `input` (`[batch, samples]`) to `real` and `imag`
/// (`[batch, n_freqs, n_frames]`). `twiddles` comes from [`FftPlan::twiddles`].
pub(crate) fn launch_stft<F: Float + CubeElement>(
    plan: &FftPlan,
    twiddles: &DeviceTensor<f32>,
    input: &DeviceTensor<F>,
    window: &DeviceTensor<F>,
    real: &DeviceTensor<F>,
    imag: &DeviceTensor<F>,
    layout: &FrameLayout,
) {
    let client = input.client();
    let units = units_per_cube(client, plan);
    unsafe {
        fft_stft_kernel::launch_unchecked::<F>(
            client,
            cube_count_spilled(layout.batch * layout.n_frames),
            CubeDim::new_1d(units as u32),
            input.buffer_arg(),
            window.buffer_arg(),
            twiddles.buffer_arg(),
            real.buffer_arg(),
            imag.buffer_arg(),
            layout.batch as u32,
            layout.n_frames as u32,
            layout.hop_length as u32,
            layout.samples as u32,
            plan.n_fft,
            plan.radices.clone(),
            layout.onesided,
            units,
        );
    }
}

/// Writes the windowed samples of every frame to `frames` (`[batch, n_frames, n_fft]`). `real` and
/// `imag` are `[batch, n_freqs, n_frames]`; only the first `n_fft / 2 + 1` frequencies are read.
pub(crate) fn launch_inverse<F: Float + CubeElement>(
    plan: &FftPlan,
    twiddles: &DeviceTensor<f32>,
    real: &DeviceTensor<F>,
    imag: &DeviceTensor<F>,
    window: &DeviceTensor<F>,
    frames: &DeviceTensor<F>,
) {
    let &[batch, n_freqs, n_frames] = real.shape() else {
        unreachable!("the caller passes [batch, n_freqs, n_frames]")
    };
    let client = real.client();
    let units = units_per_cube(client, plan);
    unsafe {
        inverse_fft_kernel::launch_unchecked::<F>(
            client,
            cube_count_spilled(batch * n_frames),
            CubeDim::new_1d(units as u32),
            real.buffer_arg(),
            imag.buffer_arg(),
            window.buffer_arg(),
            twiddles.buffer_arg(),
            frames.buffer_arg(),
            batch as u32,
            n_freqs as u32,
            n_frames as u32,
            plan.n_fft,
            plan.radices.clone(),
            units,
        );
    }
}

fn units_per_cube(client: &Client, plan: &FftPlan) -> usize {
    let max_units = client.properties().hardware.max_units_per_cube as usize;
    (plan.n_fft / 2).div_ceil(4).min(MAX_UNITS).min(max_units)
}
