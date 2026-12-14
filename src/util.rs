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
    (
        cube_count_spilled(len.div_ceil(CUBE_DIM_1D as usize)),
        CubeDim::new_1d(CUBE_DIM_1D),
    )
}

/// At least `count` cubes, spilling into the y dimension above the dispatch limit. Kernels must
/// index with the linear `CUBE_POS` or `ABSOLUTE_POS` and skip positions past the end.
pub(crate) fn cube_count_spilled(count: usize) -> CubeCount {
    let cubes = u32::try_from(count).expect("input too large for a single kernel launch");
    CubeCount::Static(
        cubes.min(MAX_CUBES_PER_DIM),
        cubes.div_ceil(MAX_CUBES_PER_DIM),
        1,
    )
}

/// Cube count and dimension covering an `x_len × y_len` grid with one unit per cell.
///
/// # Panics
/// If either side needs more than 65535 cubes (about 1M elements), the dispatch limit.
pub(crate) fn cube_2d_count_and_dims(x_len: u32, y_len: u32) -> (CubeCount, CubeDim) {
    let (cubes_x, cubes_y) = (x_len.div_ceil(CUBE_DIM_2D), y_len.div_ceil(CUBE_DIM_2D));
    assert!(
        cubes_x <= MAX_CUBES_PER_DIM && cubes_y <= MAX_CUBES_PER_DIM,
        "grid too large: {x_len} x {y_len} exceeds {} per dimension",
        MAX_CUBES_PER_DIM * CUBE_DIM_2D
    );
    (
        CubeCount::Static(cubes_x, cubes_y, 1),
        CubeDim::new_2d(CUBE_DIM_2D, CUBE_DIM_2D),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "grid too large")]
    fn test_2d_grid_beyond_dispatch_limit_panics() {
        // 65536 cubes of 16 rows exceed the per-dimension dispatch limit of 65535.
        cube_2d_count_and_dims(16, 65_536 * 16);
    }

    #[test]
    fn test_2d_grid_at_dispatch_limit() {
        let (count, _) = cube_2d_count_and_dims(65_535 * 16, 65_535 * 16);
        let CubeCount::Static(x, y, _) = count else {
            panic!("expected a static count")
        };
        assert_eq!((x, y), (65_535, 65_535));
    }
}
