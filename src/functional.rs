use cubecl::prelude::*;

// TODO pad reflect works currently only on 1D Array
#[cube]
pub fn pad_reflect<F: Float>(
    input: Array<F>,
    #[comptime] left: u32,
    #[comptime] right: u32,
) -> Array<F> {
    let len = input.len();
    let mut output = Array::new(input.len() + left + right);

    for i in 1..=left {
        output[left - i] = input[i];
    }

    for i in 0..len {
        output[i + left] = input[i];
    }

    for i in 1..=right {
        output[left + len + i] = input[len - i]
    }

    output
}
