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
    ///
    /// # Panics
    /// If the handle is smaller than `shape` requires.
    pub fn from_parts(client: Client, handle: Handle, shape: Vec<usize>) -> Self {
        let needed = shape.iter().product::<usize>() * core::mem::size_of::<F>();
        assert!(
            handle.size_in_used() as usize >= needed,
            "DeviceTensor::from_parts: shape {shape:?} needs {needed} bytes, handle has {}",
            handle.size_in_used()
        );
        Self {
            client,
            handle,
            shape,
            _elem: PhantomData,
        }
    }

    /// Reads the tensor back to the host without blocking. Use this on the web (WebGPU), where
    /// [`to_vec`](Self::to_vec) cannot wait for the GPU.
    pub async fn to_vec_async(&self) -> Vec<F> {
        if self.is_empty() {
            return Vec::new();
        }
        let bytes = self
            .client
            .read_async(vec![self.handle.clone()])
            .await
            .expect("DeviceTensor::to_vec_async: reading from the device failed")
            .remove(0);
        F::from_bytes(&bytes)[..self.len()].to_vec()
    }

    /// Reads the tensor back to the host, blocking until the GPU is done. Not available on the
    /// web; use [`to_vec_async`](Self::to_vec_async) there.
    pub fn to_vec(&self) -> Vec<F> {
        if self.is_empty() {
            return Vec::new();
        }
        let bytes = self.client.read_one_unchecked(self.handle.clone());
        F::from_bytes(&bytes)[..self.len()].to_vec()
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

    #[test]
    #[should_panic(expected = "DeviceTensor::from_parts")]
    fn test_from_parts_rejects_small_handle() {
        let client = test_client();
        let handle = client.empty(16);
        DeviceTensor::<f32>::from_parts(client, handle, vec![1, 4096]);
    }

    #[test]
    fn test_to_vec_reads_only_len_elements() {
        let client = test_client();
        let full = DeviceTensor::<f32>::from_slice(&client, &[1., 2., 3., 4., 5., 6.], [6]);
        let (client, handle, _) = full.into_parts();
        let view = DeviceTensor::<f32>::from_parts(client, handle, vec![2, 2]);
        assert_eq!(view.to_vec(), vec![1., 2., 3., 4.]);
    }

    #[test]
    fn test_to_vec_async() {
        let client = test_client();
        let full = DeviceTensor::<f32>::from_slice(&client, &[1., 2., 3., 4., 5., 6.], [6]);
        let (client, handle, _) = full.into_parts();
        let view = DeviceTensor::<f32>::from_parts(client, handle, vec![2, 2]);
        assert_eq!(
            pollster::block_on(view.to_vec_async()),
            vec![1., 2., 3., 4.]
        );
    }
}
