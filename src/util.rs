use cubecl::prelude::*;

pub fn cube_2d_count_and_dims<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dim_x: u32,
    x_len: u32,
    y_len: u32,
) -> (CubeCount, CubeDim) {
    let max_units = client.properties().hardware.max_units_per_cube;

    // let dim_x = 16u32;
    let dim_y = max_units / dim_x;

    let cube_x = x_len.div_ceil(dim_x);
    let cube_y = y_len.div_ceil(dim_y);

    (
        CubeCount::Static(cube_x, cube_y, 1),
        CubeDim::new_2d(dim_x, dim_y),
    )
}
