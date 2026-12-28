#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>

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
  for (int64_t idx = 0; idx < gradient->NumElements(); ++idx) {
    static_cast<float *>(tensor->DataPtr())[idx] +=
        rate * static_cast<const float *>(gradient->DataPtr())[idx];
  }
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

void SGDStep(const std::shared_ptr<Tensor> &grad,
             const std::shared_ptr<Tensor> &param,
             const std::shared_ptr<Tensor> &momentum_buf, float learning_rate,
             float momentum, float weight_decay, bool nesterov,
             bool has_momentum_buf) {
  CHECK_EQ(grad->NumElements(), param->NumElements());
  CHECK(grad->Dtype() == param->Dtype());
  if (momentum != 0.0f) {
    CHECK_NOTNULL(momentum_buf);
    CHECK_EQ(momentum_buf->NumElements(), param->NumElements());
    CHECK(momentum_buf->Dtype() == param->Dtype());
  }

  const size_t num_elements = param->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        const T *grad_data = static_cast<const T *>(grad->DataPtr());
        T *param_data = static_cast<T *>(param->DataPtr());
        T *buf_data =
            momentum_buf ? static_cast<T *>(momentum_buf->DataPtr()) : nullptr;

#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          float p = common::cpu::Cast<float>(param_data[idx]);
          float d_p = common::cpu::Cast<float>(grad_data[idx]);
          if (weight_decay != 0.0f) {
            d_p += weight_decay * p;
          }
          if (momentum != 0.0f) {
            float b = d_p;
            if (has_momentum_buf) {
              b += momentum * common::cpu::Cast<float>(buf_data[idx]);
            }
            buf_data[idx] = common::cpu::Cast<T>(b);
            d_p = nesterov ? (d_p + momentum * b) : b;
          }
          param_data[idx] = common::cpu::Cast<T>(p - learning_rate * d_p);
        }
      },
      "CPU SGDStep");
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDStep)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
