use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn fft_kernel<F: Float>(input: &Array<F>, output_real: &mut Array<F>, output_imag: &mut Array<F>) {
    if ABSOLUTE_POS_X >= input.len() {
        terminate!();
    }

    let mut real = F::new(0.0);
    let mut imag = F::new(0.0);

    // Precompute the angle increment
    let n_fft = F::cast_from(input.len());
    let angle_increment = F::new(-2.0 * std::f32::consts::PI) / n_fft;

    let n = ABSOLUTE_POS_X;

    // #[unroll(true)]
    for k in 0..input.len() {
        let angle = angle_increment * F::cast_from(k * n);

        // Combine the multiplication and addition
        real += input[k] * F::cos(angle);
        imag += input[k] * F::sin(angle);
    }

    // Store the real and imaginary parts in an interleaved manner
    output_real[ABSOLUTE_POS_X] = F::cast_from(real); // Real part
    output_imag[ABSOLUTE_POS_X] = F::cast_from(imag); // Imaginary part
}

pub fn fft<R: Runtime>(device: &R::Device, input: &[f32]) -> (Box<[f32]>, Box<[f32]>) {
    let client = R::client(device);
    let n = input.len();
    let size = size_of_val(input);

    let input_handle = client.create(f32::as_bytes(input));
    let real_handle = client.empty(size);
    let imag_handle = client.empty(size);

    unsafe {
        fft_kernel::launch_unchecked::<f32, R>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(n as u32, 1, 1),
            ArrayArg::from_raw_parts::<f32>(&input_handle, n, 1),
            ArrayArg::from_raw_parts::<f32>(&real_handle, n, 1),
            ArrayArg::from_raw_parts::<f32>(&imag_handle, n, 1),
        )
    };

    let binding = client.read_one(real_handle);
    let real = f32::from_bytes(&binding);
    let binding = client.read_one(imag_handle);
    let imag = f32::from_bytes(&binding);

    (Box::from(real), Box::from(imag))
}

#[cfg(test)]
mod tests {
    use crate::window::hann_window;

    use super::*;

    #[test]
    fn test_fft() {
        // >>> t = torch.arange(4)
        // >>> t
        // tensor([0, 1, 2, 3])
        // >>> torch.fft.fft(t)
        // tensor([ 6.+0.j, -2.+2.j, -2.+0.j, -2.-2.j])
        let device = Default::default();

        let input: Vec<f32> = (0..40).map(|x| x as f32).collect();
        let window: Vec<f32> = hann_window::<cubecl::wgpu::WgpuRuntime, f32>(&device, 40);
        let input = input
            .iter()
            .zip(window.iter())
            .map(|(x, y)| x * y)
            .collect::<Vec<f32>>();

        let (real, imag) = fft::<cubecl::wgpu::WgpuRuntime>(&device, &input);
        println!("Real: {real:?}");
        // println!("Imag: {imag:?}");
    }
}
