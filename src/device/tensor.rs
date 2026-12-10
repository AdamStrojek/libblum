use core::marker::PhantomData;

use cubecl::{prelude::*, server::Handle};

/// A contiguous, row-major tensor stored on a CubeCL device.
pub struct DeviceTensor<F> {
    client: Client,
    handle: Handle,
    shape: Vec<usize>,
    _elem: PhantomData<F>,
}

impl<F> Clone for DeviceTensor<F> {
    fn clone(&self) -> Self {
        Self {
            client: self.client.clone(),
            handle: self.handle.clone(),
            shape: self.shape.clone(),
            _elem: PhantomData,
        }
    }
}

impl<F> core::fmt::Debug for DeviceTensor<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeviceTensor")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl<F: Float + CubeElement> DeviceTensor<F> {
    /// Uploads `data` to the device with the given row-major `shape`.
    pub fn from_slice(client: &Client, data: &[F], shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        assert_eq!(
            n,
            data.len(),
            "DeviceTensor::from_slice: shape {shape:?} needs {n} elements, got {}",
            data.len()
        );
        Self::from_parts(
            client.clone(),
            client.create_from_slice(F::as_bytes(data)),
            shape,
        )
    }

    /// Allocates an uninitialized tensor.
    pub fn empty(client: &Client, shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        let handle = client.empty(n * core::mem::size_of::<F>());
        Self::from_parts(client.clone(), handle, shape)
    }

    /// Wraps an existing buffer. The caller guarantees it holds `shape` elements, contiguous and
    /// row-major.
    pub fn from_parts(client: Client, handle: Handle, shape: Vec<usize>) -> Self {
        Self {
            client,
            handle,
            shape,
            _elem: PhantomData,
        }
    }

    /// Reads the tensor back to the host.
    pub fn to_vec(&self) -> Vec<F> {
        if self.is_empty() {
            return Vec::new();
        }
        F::from_bytes(&self.client.read_one_unchecked(self.handle.clone())).to_vec()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    pub fn into_parts(self) -> (Client, Handle, Vec<usize>) {
        (self.client, self.handle, self.shape)
    }

    /// Reinterprets the data with a new shape of the same length.
    pub fn reshape(self, shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        assert_eq!(
            n,
            self.len(),
            "DeviceTensor::reshape: cannot reshape {:?} into {shape:?}",
            self.shape
        );
        Self { shape, ..self }
    }

    /// The buffer as a flat kernel argument.
    pub(crate) fn buffer_arg(&self) -> BufferArg {
        // SAFETY: the handle holds exactly `len()` elements of `F`.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len()) }
    }

    /// The buffer as a tensor kernel argument with contiguous row-major strides.
    pub(crate) fn tensor_arg(&self) -> TensorArg {
        let mut strides = vec![1usize; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.shape[i + 1];
        }
        // SAFETY: the handle holds `len()` elements laid out row-major for `shape`.
        unsafe {
            TensorArg::from_raw_parts(
                self.handle.clone(),
                strides.into(),
                self.shape.clone().into(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::test_client;

    #[test]
    fn test_round_trip() {
        let t = DeviceTensor::<f32>::from_slice(&test_client(), &[1., 2., 3., 4., 5., 6.], [2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.len(), 6);
        assert_eq!(t.to_vec(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn test_reshape() {
        let t = DeviceTensor::<f32>::from_slice(&test_client(), &[1., 2., 3., 4., 5., 6.], [2, 3]);
        let t = t.reshape([3, 2]);
        assert_eq!(t.shape(), &[3, 2]);
        assert_eq!(t.to_vec(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    #[should_panic(expected = "DeviceTensor::from_slice")]
    fn test_shape_mismatch_panics() {
        DeviceTensor::<f32>::from_slice(&test_client(), &[1., 2., 3., 4., 5.], [2, 3]);
    }
}
