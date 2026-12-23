#include <algorithm>
#include <cstddef>
#include <memory>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
__global__ void ReLUForwardKernel(const float *x, float *y, size_t size,
                                  bool capped) {
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += step) {
    y[i] = x[i] <= 0.0f ? 0.0f : (capped && x[i] >= 6.0f ? 6.0f : x[i]);
  }
}

__global__ void ReLUBackwardKernel(const float *x, const float *dy, float *dx,
                                   size_t size, bool capped) {
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += step) {
    dx[i] = (x[i] <= 0.0f || (capped && x[i] >= 6.0f)) ? 0.0f : dy[i];
  }
}

cudaStream_t CurrentStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

unsigned int Blocks(size_t count) {
  return static_cast<unsigned int>(
      std::min((count + 255) / 256, size_t{65535}));
}
}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input,
                                    bool capped) {
  core::DeviceGuard guard(input->GetDevice());
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const size_t count = input->NumElements();
  if (count != 0) {
    ReLUForwardKernel<<<Blocks(count), 256, 0,
                        CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()), count, capped);
    CUDA_CHECK(cudaGetLastError());
  }
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(const std::shared_ptr<Tensor> &input,
                                     const std::shared_ptr<Tensor> &grad_output,
                                     bool capped) {
  core::DeviceGuard guard(input->GetDevice());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const size_t count = input->NumElements();
  if (count != 0) {
    ReLUBackwardKernel<<<Blocks(count), 256, 0,
                         CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), count, capped);
    CUDA_CHECK(cudaGetLastError());
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, ReLUForward,
                infini_train::kernels::cuda::ReLUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, ReLUBackward,
                infini_train::kernels::cuda::ReLUBackward)
