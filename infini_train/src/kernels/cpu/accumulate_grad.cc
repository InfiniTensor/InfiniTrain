#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <type_traits>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient->Dtype() == tensor->Dtype());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        auto *out = static_cast<T *>(tensor->DataPtr());
        auto *g = static_cast<const T *>(gradient->DataPtr());
        for (size_t i = 0; i < gradient->NumElements(); ++i) {
          using Acc =
              std::conditional_t<std::is_same_v<T, double>, double, float>;
          out[i] = common::cpu::Cast<T>(common::cpu::Cast<Acc>(out[i]) +
                                        rate * common::cpu::Cast<Acc>(g[i]));
        }
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  if (param->Dtype() != DataType::kFLOAT32) {
    CHECK(grad->Dtype() == param->Dtype() && m->Dtype() == param->Dtype() &&
          v->Dtype() == param->Dtype());
    auto cast = [](const std::shared_ptr<Tensor> &x) {
      return std::make_shared<Tensor>(x->ToData(DataType::kFLOAT32));
    };
    auto p = cast(param), first = cast(m), second = cast(v);
    AdamAccumulateGrad(cast(grad), p, first, second, learning_rate, beta1,
                       beta2, eps, t);
    param->CopyFrom(p->ToData(param->Dtype()));
    m->CopyFrom(first->ToData(m->Dtype()));
    v->CopyFrom(second->ToData(v->Dtype()));
    return;
  }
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

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
