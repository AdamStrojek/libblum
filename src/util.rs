use cubecl::prelude::*;

/// Units per cube for 1D launches. WebGPU guarantees at least 256 invocations per workgroup.
pub(crate) const CUBE_DIM_1D: u32 = 256;

/// Side length of a 2D cube (16 × 16 = 256 units).
const CUBE_DIM_2D: u32 = 16;

/// Maximum cube count per dispatch dimension (WebGPU limit).
const MAX_CUBES_PER_DIM: u32 = 65_535;

/// Cube count and dimension covering `len` elements with one unit per element.
///
/// Kernels must index with `ABSOLUTE_POS`, which is linear across the cube grid: when more than
/// 65535 cubes are needed, the count spills into the y dimension.
pub(crate) fn cube_count_and_dim_1d(len: usize) -> (CubeCount, CubeDim) {
    let cubes = u32::try_from(len.div_ceil(CUBE_DIM_1D as usize))
        .expect("input too large for a single kernel launch");
    let cubes_x = cubes.min(MAX_CUBES_PER_DIM);
    let cubes_y = cubes.div_ceil(MAX_CUBES_PER_DIM);
    (
        CubeCount::Static(cubes_x, cubes_y, 1),
        CubeDim::new_1d(CUBE_DIM_1D),
    )
}

/// Cube count and dimension covering an `x_len × y_len` grid with one unit per cell.
pub(crate) fn cube_2d_count_and_dims(x_len: u32, y_len: u32) -> (CubeCount, CubeDim) {
    (
        CubeCount::Static(x_len.div_ceil(CUBE_DIM_2D), y_len.div_ceil(CUBE_DIM_2D), 1),
        CubeDim::new_2d(CUBE_DIM_2D, CUBE_DIM_2D),
    )
}
