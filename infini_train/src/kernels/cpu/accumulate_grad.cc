#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t count = gradient->NumElements();
  if (!count) return;
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [&]<typename T>() {
        WriteTarget(*tensor, [&](void *dst_ptr) {
          const bool same_tensor = gradient.get() == tensor.get();
          const auto grad_read = same_tensor ? DenseInput{std::nullopt, dst_ptr}
                                             : ReadDense(gradient.get());
          const auto *src = static_cast<const T *>(grad_read.data);
          auto *dst = static_cast<T *>(dst_ptr);
          if constexpr (sizeof(T) < sizeof(float)) {
            const float scale = static_cast<float>(common::cpu::Cast<T>(rate));
            for (size_t idx = 0; idx < count; ++idx) {
              const T delta =
                  common::cpu::Cast<T>(static_cast<float>(src[idx]) * scale);
              dst[idx] = common::cpu::Cast<T>(static_cast<float>(dst[idx]) +
                                              static_cast<float>(delta));
            }
          } else {
            const T scale = common::cpu::Cast<T>(rate);
            for (size_t idx = 0; idx < count; ++idx) {
              dst[idx] += scale * src[idx];
            }
          }
        });
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, double lr, double b1,
                        double b2, double epsilon, int64_t t) {
  const float learning_rate = static_cast<float>(lr);
  const float beta1 = static_cast<float>(b1);
  const float beta2 = static_cast<float>(b2);
  const float eps = static_cast<float>(epsilon);
  LayoutPlan plan("Adam");
  PlanAdamUpdate(plan, *grad, *param, *m, *v);
  if (!grad->NumElements()) return;
  auto input = plan.PrepareRead(grad, 0);
  auto read = input->ReadLayout();
  auto weight = param->BeginWrite();
  auto first = m->BeginWrite();
  auto second = v->BeginWrite();
  const auto *grad_data = static_cast<const float *>(read.data);
  auto *m_data = static_cast<float *>(first.MutableDataPtr());
  auto *v_data = static_cast<float *>(second.MutableDataPtr());
  auto *param_data = static_cast<float *>(weight.MutableDataPtr());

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
