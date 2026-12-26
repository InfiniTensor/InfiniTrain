# Tensor views and strides

A view owns its layout and shares a `TensorBuffer` with its parent. The buffer owns the allocation, device and release stream. Destroying a parent leaves its views valid. Writes through a writable view are visible to its siblings.

## Layout and copying

`StorageOffset()` and `Strides()` count elements. The storage index is `offset + sum(index[d] * stride[d])`. `DataPtr()` already includes the byte offset, so a kernel adds only the relative index. [Layout checks](../../infini_train/src/tensor_layout.cc) validate size arithmetic, alignment, offsets and reachable storage before rebinding. Singleton axes can have arbitrary strides. Empty views have no addressable elements.

| [Operation](../../infini_train/src/tensor_views.cc) | Storage | Backward |
| --- | --- | --- |
| Slice, Narrow, Chunk, Split | Share positive-stride ranges | Scatter contributions into the parent shape |
| Transpose, Permute | Reorder sizes and strides | Apply the inverse permutation |
| View, Reshape | Share compatible stride runs. View rejects incompatible layouts. Reshape can copy in logical order. | Restore the input shape |
| Expand | Broadcast axes have stride zero | Sum along the expanded axes |
| Contiguous | Reuse contiguous input, otherwise materialize | Preserve the gradient edge |

[Copy and write rules](../../infini_train/src/tensor_copy.cc) snapshot overlapping sources. A constant fill can address a broadcast view. Copying distinct values into repeated addresses is ambiguous. Adam and SGD check writable targets before modifying a parameter, moment or step counter.

## Ownership during backward

The first contribution to a leaf can alias the caller's backward input. [Gradient accumulation](../../infini_train/src/autograd/accumulate.cc) reuses a contiguous contribution only when both its tensor and storage are exclusively owned. Otherwise it makes a dense copy. A branch merge applies the same ownership check before adding a second contribution. This protects the caller from subsequent accumulation and `ZeroGrad(false)`.

## Preserving the order of gradient reductions

For grouped attention, the query keeps distinct key/value group, head and time axes. Keys and values share storage along a zero-stride head axis. Backward forms each head's contribution before summing over shared heads. For a contiguous FP32 gradient with at most 32 entries on a broadcast axis, CUDA and MACA can use the ordered repeat-interleave backward kernel when it is registered. MACA additionally requires the element count to fit in a signed 32-bit index. Other layouts use the ordinary sum path.

Dense row-broadcast gradients have a separate CUDA reduction. A non-finite partial sum or cancellation to zero can lose a finite contribution. The kernel revisits these columns with compensated double accumulation. This safeguard covers the tested cancellation and overflow cases. It does not guarantee correct rounding for every FP32 input.

## Binary broadcasting and gradient shapes

[BinaryForward](../../infini_train/src/autograd/elementwise.cc) validates both operands before dispatch. A provider receives the output shape on the left. Addition may swap the inputs and restore gradient order afterward. For noncommutative operations, the framework expands the left operand when necessary. When the output rank exceeds the provider metadata limit of eight axes, the adapter supplies equal shapes. An empty output contributes zeros in both original input shapes.

[SumToShape](../../infini_train/src/autograd/transform.cc) reduces the axes introduced by the framework. The provider remains responsible for its own right-hand broadcast. For a dense suffix bias, a leading singleton or transposed upstream gradient should not silently change the precision of the reduction. The [MACA implementation](../../integrations/maca/broadcast.maca) uses an error bound for short FP32 bias sums. For ambiguous finite columns it accumulates integer units of the least binary32 subnormal before rounding.

[Regression tests](../../tests/tensor/test_strided_ops.cc) cover reversed operands, two-sided broadcasting, empty axes and incompatible dimensions. [C550 results](experiments/metax-c550/README.md) separate device-level checks from each training snapshot.

## Dispatch and backend boundaries

- Floating-point elementwise operations, casts and normalization select a strided implementation when the device, dtype and layout permit. Linear and batched matmul can use transpose flags, leading dimensions and batch strides. MACA retains packed BF16 GEMM where its numerical behavior depends on the route.
- [Dispatcher](../../infini_train/src/dispatcher.cc) materializes unsupported inputs in logical order. Register the access mode of writable arguments in `ArgumentAccess` so that `WriteBack` updates the original view. Communication can require contiguous storage.
- Optional [MACA sources](../../integrations/maca/provider.cmake) build through InfiniTrain-Backends with its InfiniTrain submodule pointing here. No changes to that repository are required. CPU and CUDA use their own registrations.
- Packed attention, rotary position embeddings, saved losses and embedding gradients also affect model timing. Indexed embedding gradients present a dense logical tensor. A dense consumer restores the full storage. Adam still decays both moments for rows missing from a batch.

Set `INFINITRAIN_LAYOUT_FEEDBACK=1 GLOG_logtostderr=1 GLOG_minloglevel=0` before startup to log layout decisions, dimensions, strides, offsets and fallback reasons. `INFINITRAIN_LEGACY_VIEWS=1` selects legacy slice, transpose and split paths. `INFINITRAIN_PACK_GEMM=1` independently disables direct strided GEMM.

## Compatibility limits

The reference is [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html), [TensorImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h) and [StorageImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h). Empty view offsets are bounded by storage and can differ from PyTorch. Binary broadcasting follows InfiniTrain's right-to-left rules. Negative strides, public arbitrary [as_strided](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html), full in-place version tracking and higher-order gradients remain outside this change.

See [validation and limitations](VALIDATION.md) for test coverage and model results.
