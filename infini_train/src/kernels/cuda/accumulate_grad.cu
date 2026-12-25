#include <cmath>
#include <cstddef>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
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
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>(std::min<size_t>(
      (num_elements + threads_per_block - 1) / threads_per_block, 65535));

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
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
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
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>(std::min<size_t>(
      (num_elements + threads_per_block - 1) / threads_per_block, 65535));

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

template <typename TParam, typename TGrad>
__global__ void SGDAccumulateGradKernel(const TGrad *__restrict__ grad_data,
                                        TParam *__restrict__ param_data,
                                        TParam *__restrict__ buf_data,
                                        size_t num_elements,
                                        float learning_rate, float momentum,
                                        float dampening, float weight_decay,
                                        bool nesterov, bool is_first_step) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float p = common::cuda::Cast<float>(param_data[idx]);
    const float g = common::cuda::Cast<float>(grad_data[idx]);
    float d_p = (weight_decay != 0.0f) ? __fmaf_rn(weight_decay, p, g) : g;
    if (momentum != 0.0f) {
      float b = 0.0f;
      if (is_first_step) {
        b = d_p;
      } else {
        const float b_prev = common::cuda::Cast<float>(buf_data[idx]);
        b = __fmaf_rn(momentum, b_prev, (1.0f - dampening) * d_p);
      }
      buf_data[idx] = common::cuda::Cast<TParam>(b);
      d_p = nesterov ? __fmaf_rn(momentum, b, d_p) : b;
    }
    param_data[idx] =
        common::cuda::Cast<TParam>(__fmaf_rn(-learning_rate, d_p, p));
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buf,
                       float learning_rate, float momentum, float dampening,
                       float weight_decay, bool nesterov, bool is_first_step) {
  CHECK_NE(grad, nullptr);
  CHECK_NE(param, nullptr);
  CHECK_EQ(grad->NumElements(), param->NumElements());
  if (momentum != 0.0f) {
    CHECK_NE(momentum_buf, nullptr);
    CHECK_EQ(momentum_buf->NumElements(), param->NumElements());
  }

  const size_t num_elements = param->NumElements();
  if (num_elements == 0) {
    return;
  }

  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>(std::min<size_t>(
      (num_elements + threads_per_block - 1) / threads_per_block, 65535));

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {param->Dtype(), grad->Dtype()},
      [=]<typename TParam, typename TGrad>() {
        const TGrad *grad_ptr = static_cast<const TGrad *>(grad->DataPtr());
        TParam *param_ptr = static_cast<TParam *>(param->DataPtr());
        TParam *buf_ptr = momentum_buf
                              ? static_cast<TParam *>(momentum_buf->DataPtr())
                              : nullptr;
        SGDAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            grad_ptr, param_ptr, buf_ptr, num_elements, learning_rate, momentum,
            dampening, weight_decay, nesterov, is_first_step);
      },
      "CUDA SGDAccumulateGrad");
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
