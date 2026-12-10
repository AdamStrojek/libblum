//! # Hann Window package
//!

use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn hann_window_kernel<F: Float>(output: &mut [F]) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    let pi_const = F::new(std::f32::consts::PI);
    let window_length = F::cast_from(output.len());
    let x = pi_const / window_length;

    output[ABSOLUTE_POS] = F::powf(F::sin(F::cast_from(ABSOLUTE_POS) * x), F::new(2.));
}

pub fn hann_window<F: Float + CubeElement>(client: &Client, window_size: usize) -> Vec<F> {
    let output_handle = client.empty(window_size * core::mem::size_of::<F>());

    unsafe {
        hann_window_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(window_size as u32),
            BufferArg::from_raw_parts(output_handle.clone(), window_size),
        )
    };

    let bytes = client.read_one_unchecked(output_handle);
    F::from_bytes(&bytes).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{assert_close, test_client};

    #[test]
    fn test_hann_window_3() {
        let result = hann_window::<f32>(&test_client(), 3);
        assert_close(&result, &[0.0, 0.75, 0.75], 1e-4);
    }

    #[test]
    fn test_hann_window_4() {
        let result = hann_window::<f32>(&test_client(), 4);
        assert_close(&result, &[0.0, 0.5, 1.0, 0.5], 1e-4);
    }
}
