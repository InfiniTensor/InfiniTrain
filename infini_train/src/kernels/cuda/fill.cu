#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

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
__global__ void FillStridedKernel(T *data, T value, common::StrideMeta meta,
                                  size_t size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t linear = idx; linear < size; linear += grid_stride) {
    int64_t rem = static_cast<int64_t>(linear);
    int64_t off = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxTensorDims; ++d) {
      if (d >= meta.ndim) {
        break;
      }
      const int64_t coord = rem / meta.out_strides[d];
      rem %= meta.out_strides[d];
      off += coord * meta.strides[d];
    }
    data[off] = value;
  }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  utils::AssertNoInternalOverlap(*tensor);
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }
  if (tensor->Storage()) {
    tensor->Storage()->BumpVersion();
  }

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (tensor->IsContiguous()) {
    const int threads_per_block = 256;
    const int num_blocks = static_cast<int>(
        (num_elements + threads_per_block - 1) / threads_per_block);
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, num_elements);
        },
        "CUDA Fill");
  } else {
    const auto meta = utils::BuildStrideMeta(tensor->Dims(), tensor->Strides());
    constexpr unsigned int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        std::min<size_t>(CEIL_DIV(num_elements, kBlockSize), 65535));
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillStridedKernel<T><<<grid_size, kBlockSize, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, meta,
              num_elements);
        },
        "CUDA Fill");
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)
REGISTER_STRIDE_CAPABILITY(infini_train::Device::DeviceType::kCUDA, Fill,
                           infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CUDA_FILL_KERNEL
