use cubecl::prelude::*;

use crate::util::{cube_2d_count_and_dims, cube_count_and_dim_1d};

#[cube(launch_unchecked)]
pub fn diff_kernel<N: Numeric>(
    a: &[N],
    out: &mut [N],
    // #[comptime] n: u32 TODO
) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS + 1] - a[ABSOLUTE_POS]
    }
}

// out[i] = a[i+1] - a[i]
pub fn diff<N: Numeric + CubeElement>(
    client: &Client,
    input: &[N],
    // n: u32, TODO
) -> Vec<N> {
    if input.len() < 2 {
        return Vec::new();
    }

    let output_len = input.len() - 1;
    let size = core::mem::size_of::<N>() * output_len;

    let input_handle = client.create_from_slice(N::as_bytes(input));
    let output_handle = client.empty(size);

    let (count, dim) = cube_count_and_dim_1d(output_len);

    unsafe {
        diff_kernel::launch_unchecked::<N>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), output_len),
        )
    };

    let binding = client.read_one_unchecked(output_handle);
    N::from_bytes(&binding).to_vec()
}

const STRIDE_X: usize = 0;
const STRIDE_Y: usize = 1;

#[cube(launch_unchecked)]
pub fn subtract_outer_kernel<N: Numeric>(a: &[N], b: &[N], out: &mut Tensor<N>) {
    if (ABSOLUTE_POS_X as usize) < a.len() && (ABSOLUTE_POS_Y as usize) < b.len() {
        let x = ABSOLUTE_POS_X as usize;
        let y = ABSOLUTE_POS_Y as usize;
        let idx = out.stride(STRIDE_X) * x + out.stride(STRIDE_Y) * y;
        out[idx] = a[x] - b[y];
    }
}

pub fn subtract_outer<N: Numeric + CubeElement>(
    client: &Client,
    a: &[N],
    b: &[N],
) -> (Vec<N>, Vec<usize>) {
    let output_shape = vec![a.len(), b.len()];

    let _line_size = 1;
    let elem_size = core::mem::size_of::<N>();

    let a_handle = client.create_from_slice(N::as_bytes(a));
    let b_handle = client.create_from_slice(N::as_bytes(b));
    let output_handle = client.empty(a.len() * b.len() * elem_size);

    let (count, dim) = cube_2d_count_and_dims(a.len() as u32, b.len() as u32);

    unsafe {
        subtract_outer_kernel::launch_unchecked::<N>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(a_handle.clone(), a.len()),
            BufferArg::from_raw_parts(b_handle.clone(), b.len()),
            TensorArg::from_raw_parts(
                output_handle.clone(),
                vec![b.len(), 1].into(),
                output_shape.clone().into(),
            ),
        );
    }

    let raw_result = client.read_one_unchecked(output_handle);
    let result = N::from_bytes(&raw_result).to_vec();

    (result, output_shape)
}

#[cfg(test)]
mod tests {
    use crate::test_utils::{assert_close, test_client};

    use super::*;

    #[test]
    fn test_diff() {
        let input = [1.0, 2.0, 4.0, 7.0, 0.0];
        let expected = [1.0, 2.0, 3.0, -7.0];

        let client = &test_client();

        let result = diff::<f32>(client, &input);
        assert_eq!(&*result, expected.as_slice());
    }

    #[test]
    fn test_subtrack_outer() {
        let x = [1.0, 2.0];
        let y = [3.0, 4.0, 5.0];

        let client = &test_client();

        let (result, shape) = subtract_outer::<f32>(client, &x, &y);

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

        let client = &test_client();

        let (result, shape) = subtract_outer::<f32>(client, &x, &y);

        assert_eq!(&shape, &[33, 33]);
        assert_eq!(result[0], 64.0);
        assert_eq!(result[32], 32.0);
        assert_eq!(result[33 * 33 - 1], 0.0);
    }

    #[test]
    fn test_diff_large() {
        let input: Vec<f32> = (0..3000).map(|i| (i * i) as f32).collect();
        let result = diff::<f32>(&test_client(), &input);
        let expected: Vec<f32> = (0..2999).map(|i| (2 * i + 1) as f32).collect();
        assert_close(&result, &expected, 0.0);
    }

    #[test]
    fn test_diff_beyond_dispatch_limit() {
        // More than 65535 cubes × 256 units: needs a 2D cube count.
        let n = 17_000_000usize;
        let input: Vec<f32> = (0..n).map(|i| (i % 1000) as f32).collect();
        let result = diff::<f32>(&test_client(), &input);
        assert_eq!(result.len(), n - 1);
        for i in [0, 998, 999, 16_776_959, 16_776_960, n - 2] {
            let expected = input[i + 1] - input[i];
            assert_eq!(result[i], expected, "index {i}");
        }
    }
}
