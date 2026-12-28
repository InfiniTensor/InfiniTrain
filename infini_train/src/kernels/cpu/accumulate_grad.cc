#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <ostream>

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
  CHECK(gradient->Dtype() == tensor->Dtype())
      << "CPU AccumulateGrad: dtype mismatch";
  CHECK_EQ(gradient->NumElements(), tensor->NumElements());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        const T *grad_ptr = static_cast<const T *>(gradient->DataPtr());
        T *dst_ptr = static_cast<T *>(tensor->DataPtr());
        for (size_t idx = 0; idx < gradient->NumElements(); ++idx) {
          const float updated = common::cpu::Cast<float>(dst_ptr[idx]) +
                                rate * common::cpu::Cast<float>(grad_ptr[idx]);
          dst_ptr[idx] = common::cpu::Cast<T>(updated);
        }
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  CHECK(grad->Dtype() == param->Dtype() && grad->Dtype() == m->Dtype() &&
        grad->Dtype() == v->Dtype())
      << "CPU AdamAccumulateGrad: dtype mismatch";
  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        const T *grad_data = static_cast<const T *>(grad->DataPtr());
        T *m_data = static_cast<T *>(m->DataPtr());
        T *v_data = static_cast<T *>(v->DataPtr());
        T *param_data = static_cast<T *>(param->DataPtr());

#pragma omp parallel for
        for (size_t idx = 0; idx < grad->NumElements(); ++idx) {
          const float g = common::cpu::Cast<float>(grad_data[idx]);
          const float m_val = beta1 * common::cpu::Cast<float>(m_data[idx]) +
                              (1.0f - beta1) * g;
          const float v_val = beta2 * common::cpu::Cast<float>(v_data[idx]) +
                              (1.0f - beta2) * g * g;
          m_data[idx] = common::cpu::Cast<T>(m_val);
          v_data[idx] = common::cpu::Cast<T>(v_val);

          const float m_hat = m_val / bias_correction_m;
          const float v_hat = v_val / bias_correction_v;
          const float p_val = common::cpu::Cast<float>(param_data[idx]) -
                              learning_rate * m_hat / (std::sqrt(v_hat) + eps);
          param_data[idx] = common::cpu::Cast<T>(p_val);
        }
      },
      "CPU AdamAccumulateGrad");
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
