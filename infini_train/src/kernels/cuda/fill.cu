#include <cstddef>
#include <memory>
#include <stdexcept>

#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"
#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillStridedKernel(T *data, T value, size_t count,
                                  StridedLayout layout) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) data[RelativeOffset(layout, i)] = value;
}

void FillStrided(Tensor &tensor, Scalar scalar) {
  const auto count = tensor.NumElements();
  if (!count) return;
  auto write = tensor.BeginWrite();
  const auto layout = MakeLayout(write.dims, write.strides);
  const auto device = tensor.GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr size_t kThreads = 256;
  const auto blocks = (count + kThreads - 1) / kThreads;
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor.Dtype(),
      [&]<typename T>() {
        const T value = scalar.to<T>();
        auto dst = static_cast<T *>(write.MutableDataPtr());
        FillStridedKernel<<<blocks, kThreads, 0, stream>>>(dst, value, count,
                                                           layout);
      },
      "CUDA FillStrided");
  const auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const int num_tokens = tensor->NumElements();
  const int threads_per_block = 256;
  const int num_blocks =
      (num_tokens + threads_per_block - 1) / threads_per_block;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        const T casted_value = scalar.to<T>();
        WriteTarget(*tensor, [&](void *ptr) {
          if (num_blocks > 0) {
            FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<T *>(ptr), casted_value, tensor->NumElements());
          }
        });
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)
REGISTER_CUDA_FILL_KERNEL(FillStrided)

#undef REGISTER_CUDA_FILL_KERNEL
