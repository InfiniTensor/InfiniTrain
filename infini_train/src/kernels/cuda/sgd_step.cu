// CUDA kernel for SGD step with momentum and weight_decay.
// Replaces the vanilla AccumulateGrad fallback for GPU params.
// Formula (PyTorch standard):
//   if weight_decay != 0: g = g + wd * param
//   if momentum != 0: buf = momentum * buf + (1-dampening) * g
//                     if nesterov: g = g + momentum * buf
//                     else: g = buf
//   param = param - lr * g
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

__global__ void SGDStepKernel(float *param, const float *grad,
                              float *momentum_buf, int64_t n, float lr,
                              float momentum, float weight_decay,
                              float dampening, float nesterov_f) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;

  float g = grad[idx];
  if (weight_decay != 0.0f) {
    g += weight_decay * param[idx];
  }
  if (momentum != 0.0f && momentum_buf != nullptr) {
    float buf = momentum * momentum_buf[idx] + (1.0f - dampening) * g;
    momentum_buf[idx] = buf;
    if (nesterov_f != 0.0f) {
      g = g + momentum * buf;
    } else {
      g = buf;
    }
  }
  param[idx] -= lr * g;
}

void SGDStep(const std::shared_ptr<Tensor> &param,
             const std::shared_ptr<Tensor> &grad,
             const std::shared_ptr<Tensor> &momentum_buf, float lr,
             float momentum, float weight_decay, float dampening,
             float nesterov_f) {
  int64_t n = param->NumElements();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  float *buf_ptr =
      momentum_buf ? static_cast<float *>(momentum_buf->DataPtr()) : nullptr;

  SGDStepKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<float *>(param->DataPtr()),
      static_cast<const float *>(grad->DataPtr()), buf_ptr, n, lr, momentum,
      weight_decay, dampening, nesterov_f);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SGD_KERNEL(kernel_name)                           \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SGD_KERNEL(SGDStep)

#undef REGISTER_CUDA_SGD_KERNEL
