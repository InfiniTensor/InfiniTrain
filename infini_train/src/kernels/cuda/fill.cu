#include <cstddef>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_tokens = tensor->NumElements();
  if (!num_tokens) return;
  const int threads_per_block = 256;
  const size_t num_blocks =
      (num_tokens + threads_per_block - 1) / threads_per_block;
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
            tensor->NumElements());
      },
      "CUDA Fill");
}
template <typename T>
__global__ void FillStridedKernel(T *data, T value, size_t count,
                                  StridedIterator<1> layout) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) data[layout.Offset(i)] = value;
}

bool FillStrided(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  StridedIterator<1> layout;
  if (!layout.Init(*tensor, {tensor.get()})) return false;
  const auto count = tensor->NumElements();
  if (count == 0) return true;
  const auto device = tensor->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        FillStridedKernel<<<(count + 255) / 256, 256, 0, stream>>>(
            static_cast<T *>(tensor->DataPtr()), scalar.to<T>(), count, layout);
      },
      "CUDA FillStrided");
  return true;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)
REGISTER_CUDA_FILL_KERNEL(FillStrided)

#undef REGISTER_CUDA_FILL_KERNEL
