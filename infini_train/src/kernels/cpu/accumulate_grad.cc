#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <type_traits>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const int64_t count = gradient->NumElements();
  auto *output = static_cast<float *>(tensor->DataPtr());
  const auto *input = static_cast<const float *>(gradient->DataPtr());
  if (rate == 1.0f) {
#pragma omp parallel for simd if (count >= 65536)
    for (int64_t idx = 0; idx < count; ++idx) {
      output[idx] += input[idx];
    }
  } else {
#pragma omp parallel for simd if (count >= 65536)
    for (int64_t idx = 0; idx < count; ++idx) {
      output[idx] += rate * input[idx];
    }
  }
}

void SgdUpdate(const std::shared_ptr<Tensor> &grad,
               const std::shared_ptr<Tensor> &param,
               const std::shared_ptr<Tensor> &momentum_buffer, float lr,
               float momentum, float weight_decay) {
  CHECK(grad->Dtype() == param->Dtype());
  const int64_t count = param->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [&]<typename T>() {
        using Acc =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *gradient = static_cast<const T *>(grad->DataPtr());
        auto *parameter = static_cast<T *>(param->DataPtr());
        auto *buffer = momentum_buffer
                           ? static_cast<T *>(momentum_buffer->DataPtr())
                           : nullptr;
#pragma omp parallel for simd if (count >= 65536)
        for (int64_t i = 0; i < count; ++i) {
          const auto value = static_cast<Acc>(parameter[i]);
          // torch.optim.SGD performs the weight-decay add and parameter update
          // through TensorIterator add(..., alpha=...), whose AVX-512 paths
          // round those fused multiply-adds once. The momentum product and add
          // are separate TensorIterator calls (two roundings).
          const auto decayed = std::fma(static_cast<Acc>(weight_decay), value,
                                        static_cast<Acc>(gradient[i]));
          auto update = decayed;
          if (buffer) {
            const auto scaled =
                static_cast<Acc>(momentum) * static_cast<Acc>(buffer[i]);
            update = scaled + decayed;
            buffer[i] = static_cast<T>(update);
          }
          parameter[i] =
              static_cast<T>(std::fma(-static_cast<Acc>(lr), update, value));
        }
      },
      "CPU SgdUpdate");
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

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SgdUpdate)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
