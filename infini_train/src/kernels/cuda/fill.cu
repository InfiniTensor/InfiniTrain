#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/strided_helper.h"
#include "infini_train/src/kernels/cuda/common/strided_meta.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillStridedKernel(T *data, T value, size_t size,
                                  common_strided::CudaStridedMeta meta) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    const int64_t off =
        common_strided::CalcStridedIndex(static_cast<int64_t>(idx), meta);
    data[off] = value;
  }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const bool is_contiguous = tensor->IsContiguous();
  if (!is_contiguous && common::HasBroadcastZeroStride(*tensor)) {
    throw std::runtime_error(
        "CUDA Fill: cannot safely fill a broadcast tensor with zero stride");
  }
  const size_t num_tokens = tensor->NumElements();
  if (num_tokens == 0) {
    return;
  }
  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>((num_tokens + threads_per_block - 1) /
                                          threads_per_block);
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (!is_contiguous) {
    if (tensor->Dims().size() > common_strided::kMaxStridedDims) {
      throw std::runtime_error(
          "CUDA Fill: strided tensor ndim exceeds supported limit");
    }
    utils::StridedFeedback::Instance().RecordHit("CudaFill", tensor->Dims(),
                                                 tensor->Strides());
    const auto meta = common_strided::MakeCudaStridedMeta(tensor->Dims(),
                                                          tensor->Strides());
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillStridedKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, num_tokens,
              meta);
        },
        "CUDA FillStrided");
    return;
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(tensor->DataPtr()), casted_value, num_tokens);
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
