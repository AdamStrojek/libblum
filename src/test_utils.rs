use cubecl::prelude::Client;

/// Client for the runtime the test suite runs on.
pub(crate) fn test_client() -> Client {
    cubecl::Device::Wgpu(Default::default()).client()
}

/// Asserts both slices have the same length and every element differs by at most `eps`.
pub(crate) fn assert_close(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual {}, expected {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= eps,
            "index {i}: actual {a}, expected {e} (eps {eps})"
        );
    }
}
