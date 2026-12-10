use crate::util::cube_count_and_dim_1d;
use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn fft_kernel<F: Float>(input: &[F], output_real: &mut [F], output_imag: &mut [F]) {
    if (ABSOLUTE_POS_X as usize) >= input.len() {
        terminate!();
    }

    let mut real = F::new(0.0);
    let mut imag = F::new(0.0);

    // Precompute the angle increment
    let n_fft = F::cast_from(input.len());
    let angle_increment = F::new(-2.0 * std::f32::consts::PI) / n_fft;

    let n = (ABSOLUTE_POS_X as usize);

    // #[unroll(true)]
    for k in 0..input.len() {
        let angle = angle_increment * F::cast_from(k * n);

        // Combine the multiplication and addition
        real += input[k] * F::cos(angle);
        imag += input[k] * F::sin(angle);
    }

    // Store the real and imaginary parts in an interleaved manner
    output_real[(ABSOLUTE_POS_X as usize)] = F::cast_from(real); // Real part
    output_imag[(ABSOLUTE_POS_X as usize)] = F::cast_from(imag); // Imaginary part
}

pub fn fft(client: &Client, input: &[f32]) -> (Box<[f32]>, Box<[f32]>) {
    let n = input.len();
    if n == 0 {
        return (Box::default(), Box::default());
    }
    let size = size_of_val(input);

    let input_handle = client.create_from_slice(f32::as_bytes(input));
    let real_handle = client.empty(size);
    let imag_handle = client.empty(size);

    let (count, dim) = cube_count_and_dim_1d(n);

    unsafe {
        fft_kernel::launch_unchecked::<f32>(
            client,
            count,
            dim,
            BufferArg::from_raw_parts(input_handle.clone(), n),
            BufferArg::from_raw_parts(real_handle.clone(), n),
            BufferArg::from_raw_parts(imag_handle.clone(), n),
        )
    };

    let binding = client.read_one_unchecked(real_handle);
    let real = f32::from_bytes(&binding);
    let binding = client.read_one_unchecked(imag_handle);
    let imag = f32::from_bytes(&binding);

    (Box::from(real), Box::from(imag))
}

#[cfg(test)]
mod tests {
    use crate::test_utils::{assert_close, test_client};
    use crate::window::hann_window;

    use super::*;

    #[test]
    fn test_fft() {
        // >>> t = torch.arange(4)
        // >>> t
        // tensor([0, 1, 2, 3])
        // >>> torch.fft.fft(t)
        // tensor([ 6.+0.j, -2.+2.j, -2.+0.j, -2.-2.j])
        let client = test_client();

        let input: Vec<f32> = (0..40).map(|x| x as f32).collect();
        let window: Vec<f32> = hann_window::<f32>(&client, 40);
        let input = input
            .iter()
            .zip(window.iter())
            .map(|(x, y)| x * y)
            .collect::<Vec<f32>>();

        let (real, imag) = fft(&client, &input);
        println!("Real: {real:?}");
        // println!("Imag: {imag:?}");
    }
}
