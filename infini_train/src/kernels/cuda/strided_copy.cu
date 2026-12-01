#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T>
__global__ void StridedCopyKernel(const T *input, T *output, size_t count,
                                  StrideLayout layout) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += gridDim.x * blockDim.x) {
    output[index] = input[layout.Offset(index)];
  }
}
}  // namespace

std::shared_ptr<Tensor> StridedCopy(const std::shared_ptr<Tensor> &input) {
  const auto &dims = input->Dims();
  CHECK_LE(dims.size(), 8) << "CUDA StridedCopy rank exceeds limit";
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  StrideFeedback::Instance().RecordCopy();
  const size_t count = input->NumElements();
  if (!count) return output;
  auto layout = LayoutOf(input);
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const int blocks = std::min<size_t>(1 + (count - 1) / 256, 65535);
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        StridedCopyKernel<<<blocks, 256, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), count, layout);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA StridedCopy");
  return output;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                infini_train::kernels::cuda::StridedCopy)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, StridedCopy)
