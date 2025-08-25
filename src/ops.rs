use cubecl::{prelude::*, std::tensor::TensorHandle};

use crate::util::cube_2d_count_and_dims;

#[cube(launch_unchecked)]
pub fn diff_kernel<N: Numeric>(
    a: Array<N>,
    out: &mut Array<N>,
    // #[comptime] n: u32 TODO
) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS + 1] - a[ABSOLUTE_POS]
    }
}

// out[i] = a[i+1] - a[i]
pub fn diff<R: Runtime, N: Numeric + CubeElement>(
    device: &R::Device,
    input: &[N],
    // n: u32, TODO
) -> Vec<N> {
    let client = R::client(device);
    let output_len = input.len() - 1;
    let size = core::mem::size_of::<N>() * output_len;

    let input_handle = client.create(N::as_bytes(input));
    let output_handle = client.empty(size);

    unsafe {
        diff_kernel::launch_unchecked::<N, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(output_len as u32),
            ArrayArg::from_raw_parts::<N>(&input_handle, input.len(), 1),
            ArrayArg::from_raw_parts::<N>(&output_handle, output_len, 1),
        )
    };

    let binding = client.read_one(output_handle);
    N::from_bytes(&binding).to_vec()
}

const STRIDE_X: u32 = 0;
const STRIDE_Y: u32 = 1;

#[cube(launch_unchecked)]
pub fn subtract_outer_kernel<N: Numeric>(a: Array<N>, b: Array<N>, out: &mut Tensor<N>) {
    if ABSOLUTE_POS_X < a.len() && ABSOLUTE_POS_Y < b.len() {
        out[out.stride(STRIDE_X) * ABSOLUTE_POS_X + out.stride(STRIDE_Y) * ABSOLUTE_POS_Y] =
            a[ABSOLUTE_POS_X] - b[ABSOLUTE_POS_Y]
    }
}

pub fn subtract_outer<R: Runtime, N: Numeric + CubeElement>(
    device: &R::Device,
    a: &[N],
    b: &[N],
) -> (Vec<N>, Vec<usize>) {
    let client = R::client(device);

    let output_shape = vec![a.len(), b.len()];

    let line_size = 1;
    let elem_size = core::mem::size_of::<N>();

    let a_handle = client.create(N::as_bytes(a));
    let b_handle = client.create(N::as_bytes(b));
    let output_handle = TensorHandle::<R, N>::empty(&client, output_shape.clone());

    let (count, dim) = cube_2d_count_and_dims::<R>(&client, 16u32, a.len() as u32, b.len() as u32);

    unsafe {
        subtract_outer_kernel::launch_unchecked::<N, R>(
            &client,
            count,
            dim,
            ArrayArg::from_raw_parts::<N>(&a_handle, a.len(), line_size),
            ArrayArg::from_raw_parts::<N>(&b_handle, b.len(), line_size),
            output_handle.as_arg(line_size),
        );
    }

    let raw_result = client.read_one_tensor(output_handle.handle.copy_descriptor(
        &output_handle.shape,
        &output_handle.strides,
        elem_size,
    ));
    let result = N::from_bytes(&raw_result).to_vec();

    (result, output_shape)
}

#[cfg(test)]
mod tests {
    use cubecl::wgpu::WgpuRuntime;

    use super::*;

    #[test]
    fn test_diff() {
        let input = [1.0, 2.0, 4.0, 7.0, 0.0];
        let expected = [1.0, 2.0, 3.0, -7.0];

        let client = &Default::default();

        let result = diff::<WgpuRuntime, f32>(client, &input);
        assert_eq!(&*result, expected.as_slice());
    }

    #[test]
    fn test_subtrack_outer() {
        let x = [1.0, 2.0];
        let y = [3.0, 4.0, 5.0];

        let client = &Default::default();

        let (result, shape) = subtract_outer::<WgpuRuntime, f32>(client, &x, &y);

        let expected = [-2.0, -3.0, -4.0, -1.0, -2.0, -3.0];

        assert_eq!(&result, &expected);
        assert_eq!(&shape, &[2usize, 3usize]);
    }

    #[test]
    fn test_subtrack_outer_big() {
        // On Metal devices max_units_per_cube=1024=32*32
        // I want to exceed this limit to test behavior
        let t = 33;
        let x = (t..t * 2)
            .rev()
            .map(|x| (x - 1) as f32)
            .collect::<Vec<f32>>();
        let y = (0..t).map(|x| x as f32).collect::<Vec<f32>>();

        let client = &Default::default();

        let (result, shape) = subtract_outer::<WgpuRuntime, f32>(client, &x, &y);

        assert_eq!(&shape, &[33, 33]);
        assert_eq!(result[0], 64.0);
        assert_eq!(result[32], 32.0);
        assert_eq!(result[33 * 33 - 1], 0.0);
    }
}
