#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "infini_train/include/common/tensor_index.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size,
                           common::TensorIndex index) {
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    data[common::TensorIndexOffset(index, idx)] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  if (tensor->NumElements() == 0) return;
  if (!tensor->Layout().IsNonOverlapping())
    throw std::invalid_argument(
        "Fill cannot write an overlapping tensor layout");
  tensor->BumpVersion();
  const auto index = common::MakeTensorIndex(*tensor);
  const size_t num_tokens = tensor->NumElements();
  const int threads_per_block = 256;
  const int num_blocks = std::min<size_t>(
      65535, (num_tokens + threads_per_block - 1) / threads_per_block);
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
        FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(tensor->DataPtr()), casted_value,
            tensor->NumElements(), index);
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                     \
  REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, \
                          kernel_name,                             \
                          infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
