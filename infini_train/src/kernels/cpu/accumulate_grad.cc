#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK_EQ(static_cast<int>(gradient->Dtype()),
           static_cast<int>(tensor->Dtype()));
  const int64_t numel = static_cast<int64_t>(gradient->NumElements());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T *grad_ptr = static_cast<const T *>(gradient->DataPtr());
        T *tensor_ptr = static_cast<T *>(tensor->DataPtr());
#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float updated = common::cpu::Cast<float>(tensor_ptr[idx]) +
                                rate * common::cpu::Cast<float>(grad_ptr[idx]);
          tensor_ptr[idx] = common::cpu::Cast<T>(updated);
        }
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *m_data = static_cast<float *>(m->DataPtr());
  float *v_data = static_cast<float *>(v->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

#pragma omp parallel for
  for (size_t idx = 0; idx < grad->NumElements(); ++idx) {
    m_data[idx] = beta1 * m_data[idx] + (1 - beta1) * grad_data[idx];
    v_data[idx] =
        beta2 * v_data[idx] + (1 - beta2) * grad_data[idx] * grad_data[idx];

    const float m_hat = m_data[idx] / bias_correction_m;
    const float v_hat = v_data[idx] / bias_correction_v;

    param_data[idx] -= learning_rate * m_hat / (std::sqrt(v_hat) + eps);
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

  const int64_t numel = static_cast<int64_t>(param->NumElements());
  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {param->Dtype(), grad->Dtype()},
      [=]<typename TParam, typename TGrad>() {
        const TGrad *grad_data = static_cast<const TGrad *>(grad->DataPtr());
        TParam *param_data = static_cast<TParam *>(param->DataPtr());
        TParam *buf_data = momentum_buf
                               ? static_cast<TParam *>(momentum_buf->DataPtr())
                               : nullptr;

#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float p = common::cpu::Cast<float>(param_data[idx]);
          const float g = common::cpu::Cast<float>(grad_data[idx]);
          float d_p = (weight_decay != 0.0f) ? (g + weight_decay * p) : g;
          if (momentum != 0.0f) {
            float b = 0.0f;
            if (is_first_step) {
              b = d_p;
            } else {
              b = momentum * common::cpu::Cast<float>(buf_data[idx]) +
                  (1.0f - dampening) * d_p;
            }
            buf_data[idx] = common::cpu::Cast<TParam>(b);
            d_p = nesterov ? (d_p + momentum * b) : b;
          }
          param_data[idx] = common::cpu::Cast<TParam>(p - learning_rate * d_p);
        }
      },
      "CPU SGDAccumulateGrad");
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
