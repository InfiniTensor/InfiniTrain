// CUDA kernels for ReLU and ReLU6: element-wise max(0, x) and min(max(0,x),6).
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

// ---------------------------------------------------------------------------
// ReLU
// ---------------------------------------------------------------------------
__global__ void ReluForwardKernel(const float *input, float *output,
                                  int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    output[idx] = input[idx] > 0.0f ? input[idx] : 0.0f;
  }
}

__global__ void ReluBackwardKernel(const float *grad_output, const float *input,
                                   float *grad_input, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    grad_input[idx] = input[idx] > 0.0f ? grad_output[idx] : 0.0f;
  }
}

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  int64_t n = input->NumElements();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  ReluForwardKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()), n);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> ReluBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &input) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  int64_t n = input->NumElements();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  ReluBackwardKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), n);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

// ---------------------------------------------------------------------------
// ReLU6
// ---------------------------------------------------------------------------
__global__ void Relu6ForwardKernel(const float *input, float *output,
                                   int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = input[idx];
    v = v > 0.0f ? v : 0.0f;
    v = v < 6.0f ? v : 6.0f;
    output[idx] = v;
  }
}

__global__ void Relu6BackwardKernel(const float *grad_output,
                                    const float *input, float *grad_input,
                                    int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float x = input[idx];
    float mask = (x > 0.0f && x < 6.0f) ? 1.0f : 0.0f;
    grad_input[idx] = grad_output[idx] * mask;
  }
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  int64_t n = input->NumElements();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  Relu6ForwardKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()), n);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  int64_t n = input->NumElements();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  Relu6BackwardKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), n);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_RELU_KERNEL(ReluForward)
REGISTER_CUDA_RELU_KERNEL(ReluBackward)
REGISTER_CUDA_RELU_KERNEL(Relu6Forward)
REGISTER_CUDA_RELU_KERNEL(Relu6Backward)

#undef REGISTER_CUDA_RELU_KERNEL
