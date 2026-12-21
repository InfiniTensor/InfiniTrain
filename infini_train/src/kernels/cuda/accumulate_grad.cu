#include <algorithm>
#include <cmath>
#include <memory>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        AccumulateGradKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    m_data[idx] =
        common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                          common::cuda::Cast<T>(1 - beta1) * grad_data[idx]);
    v_data[idx] = common::cuda::Fma(
        common::cuda::Cast<T>(beta2), v_data[idx],
        common::cuda::Cast<T>(1 - beta2) * grad_data[idx] * grad_data[idx]);

    const float m_hat =
        common::cuda::Cast<float>(m_data[idx]) / bias_correction_m;
    const float v_hat =
        common::cuda::Cast<float>(v_data[idx]) / bias_correction_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>(learning_rate * m_hat *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  size_t num_elements = grad->NumElements();

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
      },
      "CUDA AdamAccumulateGrad");
}
template <typename T>
__global__ void SgdAccumulateGradKernel(const T *grad_ptr, T *param_ptr,
                                        T *momentum_ptr, size_t num_elements,
                                        float learning_rate, float momentum,
                                        float dampening, float weight_decay,
                                        bool nesterov, bool first_step) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float g = common::cuda::Cast<float>(grad_ptr[idx]);
    if (weight_decay != 0.0f) {
      g += weight_decay * common::cuda::Cast<float>(param_ptr[idx]);
    }

    if (momentum != 0.0f && momentum_ptr != nullptr) {
      const float prev =
          first_step ? g
                     : momentum * common::cuda::Cast<float>(momentum_ptr[idx]) +
                           (1.0f - dampening) * g;
      momentum_ptr[idx] = common::cuda::Cast<T>(prev);
      g = nesterov ? g + momentum * prev : prev;
    }

    param_ptr[idx] = common::cuda::Sub(
        param_ptr[idx], common::cuda::Cast<T>(learning_rate * g));
  }
}

void SgdAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float dampening,
                       float weight_decay, bool nesterov, bool first_step) {
  size_t num_elements = grad->NumElements();

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        SgdAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()),
            momentum_buffer ? static_cast<T *>(momentum_buffer->DataPtr())
                            : nullptr,
            num_elements, learning_rate, momentum, dampening, weight_decay,
            nesterov, first_step);
      },
      "CUDA SgdAccumulateGrad");
}

template <typename T>
__global__ void UnscaleAndCheckInfKernel(T *__restrict__ grad_ptr,
                                         size_t num_elements, float inv_scale,
                                         float *__restrict__ found_inf) {
  bool overflow = false;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = common::cuda::Cast<float>(grad_ptr[idx]) * inv_scale;
    grad_ptr[idx] = common::cuda::Cast<T>(v);
    if (!isfinite(v)) {
      overflow = true;
    }
  }
  if (overflow) {
    *found_inf = 1.0f;
  }
}

void UnscaleAndCheckInf(const std::shared_ptr<Tensor> &grad, float inv_scale,
                        const std::shared_ptr<Tensor> &found_inf) {
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(
      std::min<size_t>((num_elements + kThreads - 1) / kThreads, 65535));
  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        UnscaleAndCheckInfKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<T *>(grad->DataPtr()), num_elements, inv_scale,
            static_cast<float *>(found_inf->DataPtr()));
      },
      "CUDA UnscaleAndCheckInf");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SgdAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleAndCheckInf)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
