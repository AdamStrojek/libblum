//! Zero-copy conversion between burn float tensors and [`DeviceTensor`].

use burn_backend::TensorMetadata;
use burn_cubecl::{Cube, CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use burn_fusion::{FusionBackend, NoOp, client::GlobalFusionClient, stream::StreamId};
use burn_ir::{BackendIr, InitOperationIr, OperationIr};
use burn_tensor::{DType, Shape, Tensor};

use crate::device::DeviceTensor;

/// What is needed to wrap a result back into a burn tensor on the input's device.
pub(crate) struct Context {
    /// The input was on an autodiff device; outputs are put back on it (without a gradient path).
    autodiff: bool,
    client: GlobalFusionClient<<CubeBackend as FusionBackend>::FusionRuntime>,
    device: burn_cubecl::CubeDevice,
}

/// Moves a float tensor on a CubeCL device into a contiguous `DeviceTensor<f32>`.
pub(crate) fn into_device<const D: usize>(tensor: Tensor<D>) -> (DeviceTensor<f32>, Context) {
    // Feature extraction is not differentiable: strip the autodiff layer and restore it on output.
    let autodiff = tensor.is_autodiff();
    let fusion = tensor
        .without_autodiff()
        .try_into_primitive::<Cube>()
        .unwrap_or_else(|err| {
            panic!("libblum::burn: tensor must be a float tensor on a CubeCL device: {err:?}")
        });
    let client = fusion.client.clone();
    let cube: CubeTensor = client.resolve_tensor_float::<CubeBackend>(fusion);
    assert_eq!(
        cube.dtype,
        DType::F32,
        "libblum::burn: only f32 tensors are supported, got {:?}",
        cube.dtype
    );
    let cube = into_contiguous(cube);
    let shape = cube.shape().to_vec();
    let device = cube.device.clone();
    let tensor = DeviceTensor::from_parts(cube.client.clone(), cube.handle.clone(), shape);
    (
        tensor,
        Context {
            autodiff,
            client,
            device,
        },
    )
}

/// Wraps a `DeviceTensor<f32>` produced on the context's device as a burn tensor.
pub(crate) fn from_device<const D: usize>(tensor: DeviceTensor<f32>, ctx: &Context) -> Tensor<D> {
    let (client, handle, shape) = tensor.into_parts();
    let shape = Shape::from(shape);
    let cube = CubeTensor::new_contiguous(
        client,
        ctx.device.clone(),
        shape.clone(),
        handle,
        DType::F32,
    );

    let handle = <CubeBackend as BackendIr>::float_tensor_handle(cube);
    let fusion_client = ctx.client.clone();
    let desc = InitOperationIr::create(shape, DType::F32, || {
        fusion_client.register_tensor_handle(handle)
    });
    let fusion = ctx
        .client
        .register(
            StreamId::current(),
            OperationIr::Init(desc),
            NoOp::<CubeBackend>::new(),
        )
        .pop()
        .expect("an init operation has exactly one output");
    let tensor = Tensor::from_primitive::<Cube>(fusion);
    if ctx.autodiff {
        tensor.autodiff()
    } else {
        tensor
    }
}
