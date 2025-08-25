//! # Hann Window package
//!

use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn hann_window_kernel<F: Float>(output: &mut Array<F>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }

    let pi_const = F::new(std::f32::consts::PI);
    let window_length = F::cast_from(output.len());
    let x = pi_const / window_length;

    output[ABSOLUTE_POS] = F::powf(F::sin(F::cast_from(ABSOLUTE_POS) * x), F::new(2.));
}

pub fn hann_window<R: Runtime, F: Float + CubeElement>(
    device: &R::Device,
    window_size: usize,
) -> Vec<F> {
    let client = R::client(device);
    let line_size = 1;
    let output_handle = client.empty(window_size * core::mem::size_of::<F>());

    unsafe {
        hann_window_kernel::launch_unchecked::<F, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(window_size as u32, 1, 1),
            ArrayArg::from_raw_parts::<F>(&output_handle, window_size, line_size),
        )
    };

    let bytes = client.read_one(output_handle);
    F::from_bytes(&bytes).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window_3() {
        let result = hann_window::<cubecl::wgpu::WgpuRuntime, f32>(&Default::default(), 3);
        let expected = [0.0f32, 0.75f32, 0.75f32];
        assert_eq!(result.len(), expected.len());
        for (x, y) in result.iter().zip(&expected) {
            assert!(
                (x - y).abs() < 0.0001f32,
                "{x} is not close enough to {y} in {result:?}"
            );
        }
        println!("Result: {result:?}");
    }

    #[test]
    fn test_hann_window_4() {
        let result = hann_window::<cubecl::wgpu::WgpuRuntime, f32>(&Default::default(), 4);
        let expected = [0.0f32, 0.5f32, 1.0f32, 0.5f32];
        assert_eq!(result.len(), expected.len());
        for (x, y) in result.iter().zip(&expected) {
            assert!(
                (x - y).abs() < 0.0001f32,
                "{x} is not close enough to {y} in {result:?}"
            );
        }
        println!("Result: {result:?}");
    }
}
