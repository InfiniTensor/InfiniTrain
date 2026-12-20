#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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

template <typename T>
__global__ void StridedFillKernel(T *data, T value, size_t size,
                                  const int64_t *dims, const int64_t *strides,
                                  int64_t ndim) {
  const int64_t linear = blockIdx.x * blockDim.x + threadIdx.x;
  if (linear >= size) {
    return;
  }
  int64_t remaining = linear;
  int64_t offset = 0;
  for (int64_t dim = ndim - 1; dim >= 0; --dim) {
    const int64_t coordinate = remaining % dims[dim];
    remaining /= dims[dim];
    offset += coordinate * strides[dim];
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

  int64_t *device_metadata = nullptr;
  const int64_t ndim = tensor->Dims().size();
  if (!tensor->IsContiguous()) {
    std::vector<int64_t> metadata;
    metadata.reserve(2 * ndim);
    metadata.insert(metadata.end(), tensor->Dims().begin(),
                    tensor->Dims().end());
    metadata.insert(metadata.end(), tensor->Strides().begin(),
                    tensor->Strides().end());
    cudaMallocAsync(&device_metadata, metadata.size() * sizeof(int64_t),
                    cuda_stream);
    cudaMemcpyAsync(device_metadata, metadata.data(),
                    metadata.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                    cuda_stream);
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        if (tensor->IsContiguous()) {
          FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value,
              tensor->NumElements());
        } else {
          StridedFillKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<T *>(tensor->DataPtr()), casted_value,
                  tensor->NumElements(), device_metadata,
                  device_metadata + ndim, ndim);
        }
      },
      "CUDA Fill");
  if (device_metadata != nullptr) {
    cudaFreeAsync(device_metadata, cuda_stream);
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
