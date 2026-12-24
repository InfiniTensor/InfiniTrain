#include <cmath>
#include <cstddef>
#include <cstdint>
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
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient != nullptr && tensor != nullptr);
  CHECK_EQ(gradient->NumElements(), tensor->NumElements());
  CHECK(gradient->Dtype() == tensor->Dtype())
      << "CPU AccumulateGrad requires matching tensor dtypes";
  const int64_t num_elements = static_cast<int64_t>(gradient->NumElements());
  if (num_elements == 0) {
    return;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [&]<typename T>() {
        using ComputeT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *grad_ptr = static_cast<const T *>(gradient->DataPtr());
        auto *tensor_ptr = static_cast<T *>(tensor->DataPtr());
        const ComputeT rate_c = static_cast<ComputeT>(rate);
#pragma omp parallel for if (num_elements >= 16384)
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          const ComputeT acc = static_cast<ComputeT>(tensor_ptr[idx]) +
                               rate_c * static_cast<ComputeT>(grad_ptr[idx]);
          tensor_ptr[idx] = static_cast<T>(acc);
        }
      },
      "CPU AccumulateGrad");
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       float dampening, bool nesterov, int64_t t) {
  CHECK(grad != nullptr && param != nullptr);
  CHECK_EQ(grad->NumElements(), param->NumElements());
  CHECK(grad->Dtype() == param->Dtype());
  if (momentum != 0.0f) {
    CHECK(momentum_buffer != nullptr);
    CHECK_EQ(momentum_buffer->NumElements(), param->NumElements());
    CHECK(momentum_buffer->Dtype() == param->Dtype());
  }

  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [&]<typename T>() {
        using ComputeT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *grad_data = static_cast<const T *>(grad->DataPtr());
        auto *param_data = static_cast<T *>(param->DataPtr());
        auto *v_data = momentum != 0.0f
                           ? static_cast<T *>(momentum_buffer->DataPtr())
                           : nullptr;
        const ComputeT lr = static_cast<ComputeT>(learning_rate);
        const ComputeT mu = static_cast<ComputeT>(momentum);
        const ComputeT wd = static_cast<ComputeT>(weight_decay);
        const ComputeT damp = static_cast<ComputeT>(1.0f - dampening);
        const bool first_step = (t == 1);

#pragma omp parallel for
        for (int64_t idx = 0; idx < static_cast<int64_t>(num_elements); ++idx) {
          ComputeT d_p = static_cast<ComputeT>(grad_data[idx]);
          const ComputeT p = static_cast<ComputeT>(param_data[idx]);
          if (wd != ComputeT(0)) {
            d_p += wd * p;
          }
          if (mu != ComputeT(0)) {
            const ComputeT v =
                first_step
                    ? d_p
                    : mu * static_cast<ComputeT>(v_data[idx]) + damp * d_p;
            v_data[idx] = static_cast<T>(v);
            d_p = nesterov ? (d_p + mu * v) : v;
          }
          param_data[idx] = static_cast<T>(p - lr * d_p);
        }
      },
      "CPU SGDAccumulateGrad");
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
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
