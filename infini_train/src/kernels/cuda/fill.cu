#include <cstddef>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/launch.h"
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
#include "infini_train/src/kernels/cuda/common/launch_trace.h"
#endif
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {

template <bool strided, typename T>
__global__ void FillKernel(T *data, T value, size_t size,
                           StrideLayout layout = {}) {
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    data[strided ? layout.Offset(idx) : idx] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  size_t num_tokens = tensor->NumElements();
  if (!num_tokens) return;
  if (!tensor->IsContiguous() && tensor->Dims().size() > 8) {
    const auto slices = tensor->Strides().front() ? tensor->Dims().front() : 1;
    for (int64_t index = 0; index < slices; ++index)
      Fill(LeadingSlice(tensor, index), scalar);
    return;
  }
  auto layout = LayoutOf(tensor);
  for (int axis = 0; axis < layout.rank; ++axis) {
    if (!layout.strides[axis]) {
      num_tokens /= layout.sizes[axis];
      layout.sizes[axis] = 1;
    }
  }
  const bool parallel =
      CanFillInParallel(layout.rank, layout.sizes, layout.strides);
  const int threads_per_block = parallel ? kFillThreads : 1;
  const int num_blocks = parallel ? FillBlocks(num_tokens) : 1;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
        last_fill = {num_blocks, threads_per_block, layout.rank != 0};
#endif
        if (layout.rank) {
          FillKernel<true><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, num_tokens,
              layout);
        } else
          FillKernel<false><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value,
              tensor->NumElements());
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                                \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
