use cubecl::prelude::*;

use super::DeviceTensor;
use crate::util::cube_count_and_dim_1d;

/// Copies every row of a `[batch, samples]` buffer into a row of `length`, starting at `offset`;
/// the rest is zero.
#[cube(launch_unchecked)]
fn fix_length_kernel<F: Float>(
    input: &[F],
    output: &mut [F],
    samples: u32,
    length: u32,
    offset: u32,
) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    let samples = samples as usize;
    let length = length as usize;
    let row = ABSOLUTE_POS / length;
    let column = ABSOLUTE_POS % length;
    let offset = offset as usize;

    let mut value = F::new(0.0_f32);
    if column >= offset && column - offset < samples {
        value = input[row * samples + column - offset];
    }
    output[ABSOLUTE_POS] = value;
}

/// Makes every signal exactly `length` samples long: zeros are appended to shorter signals and
/// the end of longer ones is cut off (like `librosa.util.fix_length`).
///
/// `signals` is `[batch, samples]` (or `[samples]` for a single signal); returns
/// `[batch, length]`.
pub fn fix_length<F: Float + CubeElement>(
    signals: &DeviceTensor<F>,
    length: usize,
) -> DeviceTensor<F> {
    let (batch, samples) = match *signals.shape() {
        [samples] => (1, samples),
        [batch, samples] => (batch, samples),
        ref shape => panic!("device::fix_length: signals must be [batch, samples], got {shape:?}"),
    };
    launch_fix_length(signals, batch, samples, length, 0)
}

/// Centres a `[n]` buffer between zeros (like `librosa.util.pad_center`); returns `[length]`.
pub(crate) fn pad_center<F: Float + CubeElement>(
    window: &DeviceTensor<F>,
    length: usize,
) -> DeviceTensor<F> {
    let n = window.len();
    launch_fix_length(window, 1, n, length, (length - n) / 2).reshape([length])
}

fn launch_fix_length<F: Float + CubeElement>(
    signals: &DeviceTensor<F>,
    batch: usize,
    samples: usize,
    length: usize,
    offset: usize,
) -> DeviceTensor<F> {
    if samples == length {
        return signals.clone().reshape([batch, samples]);
    }

    let client = signals.client();
    let output = DeviceTensor::<F>::empty(client, [batch, length]);
    if output.is_empty() {
        return output;
    }
    let (count, dim) = cube_count_and_dim_1d(output.len());
    unsafe {
        fix_length_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            signals.buffer_arg(),
            output.buffer_arg(),
            samples as u32,
            length as u32,
            offset as u32,
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::test_client;

    fn input() -> DeviceTensor<f32> {
        DeviceTensor::from_slice(&test_client(), &[1., 2., 3., 4., 5., 6.], [2, 3])
    }

    #[test]
    fn test_pads_each_row() {
        let out = fix_length(&input(), 5);
        assert_eq!(out.shape(), &[2, 5]);
        assert_eq!(out.to_vec(), vec![1., 2., 3., 0., 0., 4., 5., 6., 0., 0.]);
    }

    #[test]
    fn test_trims_each_row() {
        let out = fix_length(&input(), 2);
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.to_vec(), vec![1., 2., 4., 5.]);
    }

    #[test]
    fn test_same_length_is_unchanged() {
        let out = fix_length(&input(), 3);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.to_vec(), input().to_vec());
    }

    #[test]
    fn test_accepts_single_signal() {
        let signal = DeviceTensor::<f32>::from_slice(&test_client(), &[1., 2., 3.], [3]);
        let out = fix_length(&signal, 4);
        assert_eq!(out.shape(), &[1, 4]);
        assert_eq!(out.to_vec(), vec![1., 2., 3., 0.]);
    }

    #[test]
    fn test_pads_empty_signal() {
        let empty = DeviceTensor::<f32>::from_slice(&test_client(), &[], [2, 0]);
        assert_eq!(fix_length(&empty, 2).to_vec(), vec![0.; 4]);
    }

    #[test]
    #[should_panic(expected = "device::fix_length: signals must be [batch, samples]")]
    fn test_rejects_3d() {
        fix_length(&input().reshape([1, 2, 3]), 4);
    }
}
