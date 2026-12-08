#include <cmath>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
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
__global__ void SGDAccumulateGradKernel(const T *grad_data, T *param_data,
                                        T *buf_data, size_t num_elements,
                                        float learning_rate, float momentum,
                                        float weight_decay,
                                        bool is_first_step) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float p = common::cuda::Cast<float>(param_data[idx]);
    float d_p = common::cuda::Cast<float>(grad_data[idx]);
    if (weight_decay != 0.0f) {
      d_p += weight_decay * p;
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float b =
          is_first_step
              ? d_p
              : (momentum * common::cuda::Cast<float>(buf_data[idx]) + d_p);
      buf_data[idx] = common::cuda::Cast<T>(b);
      d_p = b;
    }
    param_data[idx] = common::cuda::Cast<T>(p - learning_rate * d_p);
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       bool is_first_step) {
  size_t num_elements = grad->NumElements();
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
        T *buf_ptr = momentum_buffer
                         ? static_cast<T *>(momentum_buffer->DataPtr())
                         : nullptr;
        SGDAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), buf_ptr, num_elements,
            learning_rate, momentum, weight_decay, is_first_step);
      },
      "CUDA SGDAccumulateGrad");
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
__global__ void UnscaleGradAndCheckInfKernel(float *grad_data,
                                             size_t num_elements,
                                             float inv_scale,
                                             float *found_inf) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float v = grad_data[idx] * inv_scale;
    if (!isfinite(v)) {
      *found_inf = 1.0f;
    }
    grad_data[idx] = v;
  }
}

void UnscaleGradAndCheckInf(const std::shared_ptr<Tensor> &grad,
                            float inv_scale,
                            const std::shared_ptr<Tensor> &found_inf) {
  CHECK_EQ(static_cast<int>(grad->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(found_inf->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int num_blocks =
      static_cast<int>((num_elements + kThreads - 1) / kThreads);
  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  UnscaleGradAndCheckInfKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
      static_cast<float *>(grad->DataPtr()), num_elements, inv_scale,
      static_cast<float *>(found_inf->DataPtr()));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleGradAndCheckInf)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
