#include <algorithm>
#include <cstddef>
#include <memory>

#include "infini_train/include/common/cuda/strided_index.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

// 非连续视图的原地写入：按目标 strides 落址，不做任何中间拷贝。
template <typename T>
__global__ void FillStridedKernel(T *data, T value,
                                  common::cuda::StridedMeta meta,
                                  size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    data[common::cuda::StridedOffset(static_cast<int64_t>(idx), meta)] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // 非连续视图必须按 stride 原地写入，不能改成"先算连续副本再整体覆盖"，
  // 否则会破坏视图背后的其它数据。
  const bool strided = !tensor->IsContiguous();
  const common::cuda::StridedMeta meta =
      strided ? common::cuda::MakeStridedMeta(tensor->Dims(), tensor->Strides())
              : common::cuda::StridedMeta{};

  const int threads_per_block = 256;
  const size_t num_blocks = std::min<size_t>(
      CEIL_DIV(num_elements, static_cast<size_t>(threads_per_block)), 65535);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        if (strided) {
          FillStridedKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<T *>(tensor->DataPtr()), casted_value, meta,
                  num_elements);
        } else {
          FillKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, num_elements);
        }
      },
      "CUDA Fill");

  auto &stride_feedback = feedback::StrideFeedback::Instance();
  if (stride_feedback.enabled()) {
    stride_feedback.Record(
        "Fill", feedback::StrideSupport::kNative,
        strided ? "strided in-place fill" : "contiguous fill",
        feedback::DescribeLayout(*tensor));
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
