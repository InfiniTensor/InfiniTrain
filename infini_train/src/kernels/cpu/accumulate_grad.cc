#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient->Dtype() == tensor->Dtype() &&
        gradient->Dims() == tensor->Dims());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        using Acc = std::conditional_t<sizeof(T) < sizeof(float), float, T>;
        const auto *src = static_cast<const T *>(
            static_cast<const Tensor &>(*gradient).DataPtr());
        auto *dst = static_cast<T *>(tensor->DataPtr());
        for (size_t idx = 0; idx < gradient->NumElements(); ++idx)
          dst[idx] =
              common::cpu::Cast<T>(common::cpu::Cast<Acc>(dst[idx]) +
                                   rate * common::cpu::Cast<Acc>(src[idx]));
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  CHECK(grad->Dtype() == param->Dtype() &&
        m->Dtype() == optimizers::AdamMomentType(param->Dtype()) &&
        v->Dtype() == m->Dtype());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [&]<typename T>() {
        using Acc = std::conditional_t<sizeof(T) < sizeof(float), float, T>;
        const auto *grad_data = static_cast<const T *>(
            static_cast<const Tensor &>(*grad).DataPtr());
        auto *m_data = static_cast<Acc *>(m->DataPtr());
        auto *v_data = static_cast<Acc *>(v->DataPtr());
        auto *param_data = static_cast<T *>(param->DataPtr());

        const float bias_correction_m = 1.0f - std::pow(beta1, t);
        const float bias_correction_v = 1.0f - std::pow(beta2, t);

#pragma omp parallel for
        for (size_t idx = 0; idx < grad->NumElements(); ++idx) {
          const Acc gradient = common::cpu::Cast<Acc>(grad_data[idx]);
          const Acc moment = beta1 * m_data[idx] + (1 - beta1) * gradient;
          const Acc variance =
              beta2 * v_data[idx] + (1 - beta2) * gradient * gradient;
          m_data[idx] = moment;
          v_data[idx] = variance;
          const Acc m_hat = moment / bias_correction_m;
          const Acc v_hat = variance / bias_correction_v;
          param_data[idx] = common::cpu::Cast<T>(
              common::cpu::Cast<Acc>(param_data[idx]) -
              learning_rate * m_hat / (std::sqrt(v_hat) + eps));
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
