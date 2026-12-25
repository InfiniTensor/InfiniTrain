#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx] = value;
  }
}

// Writes the value to the elements covered by a strided view, leaving the rest
// of the shared storage untouched.
template <typename T>
__global__ void StridedFillKernel(T *data, T value, const int64_t *dims,
                                  const int64_t *strides, int num_dims,
                                  int64_t total_elements) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elements) {
    return;
  }

  int64_t offset = 0;
  int64_t remaining = idx;
  for (int d = num_dims - 1; d >= 0; --d) {
    const int64_t coord = remaining % dims[d];
    remaining /= dims[d];
    offset += coord * strides[d];
  }
  data[offset] = value;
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

  if (tensor->IsContiguous()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value,
              tensor->NumElements());
        },
        "CUDA Fill");
    return;
  }

  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();

  int64_t *dims_dev = nullptr;
  int64_t *strides_dev = nullptr;
  cudaMallocAsync(&dims_dev, dims.size() * sizeof(int64_t), cuda_stream);
  cudaMallocAsync(&strides_dev, strides.size() * sizeof(int64_t), cuda_stream);
  cudaMemcpyAsync(dims_dev, dims.data(), dims.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, cuda_stream);
  cudaMemcpyAsync(strides_dev, strides.data(), strides.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, cuda_stream);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        StridedFillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(tensor->DataPtr()), casted_value, dims_dev,
            strides_dev, static_cast<int>(dims.size()),
            static_cast<int64_t>(tensor->NumElements()));
      },
      "CUDA StridedFill");

  cudaFreeAsync(dims_dev, cuda_stream);
  cudaFreeAsync(strides_dev, cuda_stream);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
