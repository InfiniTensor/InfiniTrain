#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <ostream>
#include <type_traits>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient_raw, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient_raw->GetDevice() == tensor->GetDevice())
      << "AccumulateGrad: device mismatch";
  CHECK(gradient_raw->Dtype() == tensor->Dtype())
      << "AccumulateGrad: dtype mismatch";
  CHECK_EQ(gradient_raw->NumElements(), tensor->NumElements())
      << "AccumulateGrad: element count mismatch";
  CHECK(tensor->IsContiguous())
      << "AccumulateGrad: expected contiguous destination";
  if (tensor->NumElements() == 0) {
    return;
  }
  const auto gradient = gradient_raw->ContiguousForOp("AccumulateGrad");
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [&]<typename T>() {
        using Compute =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *src = static_cast<const T *>(gradient->DataPtr());
        auto *dst = static_cast<T *>(tensor->DataPtr());
        const auto count = gradient->NumElements();
        for (size_t i = 0; i < count; ++i) {
          dst[i] = static_cast<T>(static_cast<Compute>(dst[i]) +
                                  rate * static_cast<Compute>(src[i]));
        }
      },
      "CPU AccumulateGrad");
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad_raw,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  // 梯度可能来自 view（非连续），param/m/v 恒为连续布局
  const auto grad = grad_raw->ContiguousForOp("AdamAccumulateGrad");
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
