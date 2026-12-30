#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void SGDUpdate(std::shared_ptr<Tensor> parameter,
               std::shared_ptr<Tensor> gradient,
               std::shared_ptr<Tensor> velocity, float lr, float momentum,
               float decay) {
  CHECK(parameter->Dtype() == DataType::kFLOAT32);
  auto *p = static_cast<float *>(parameter->DataPtr());
  const auto *g = static_cast<const float *>(gradient->DataPtr());
  auto *v = velocity ? static_cast<float *>(velocity->DataPtr()) : nullptr;
  const auto size = parameter->NumElements();
  // Use one rounding for the scaled additions. Momentum still consists
  // of a separate multiply and add, matching the optimizer's two updates.
  auto add_scaled = [](float value, float scale, float term) {
#ifdef INFINI_USE_MKL_AVX2
    return std::fma(scale, term, value);
#else
    return value + scale * term;
#endif
  };
#if defined(INFINI_USE_MKL_AVX2) && defined(_OPENMP)
#pragma omp parallel for schedule(static) if (size >= 65536)
#endif
  for (size_t j = 0; j < size; ++j) {
    float update = add_scaled(g[j], decay, p[j]);
    if (v) {
      v[j] = momentum * v[j] + update;
      update = v[j];
    }
    p[j] = add_scaled(p[j], -lr, update);
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient->GetDevice() == tensor->GetDevice());
  CHECK(gradient->Dims() == tensor->Dims());
  CHECK(gradient->Dtype() == tensor->Dtype());
  CHECK_EQ(gradient->is_nhwc(), tensor->is_nhwc());
  CHECK(gradient->Dtype() == DataType::kFLOAT32);
  if (gradient->NumElements() == 0) return;
  const auto size = gradient->NumElements();
  const auto *src = static_cast<const float *>(gradient->DataPtr());
  auto *dst = static_cast<float *>(tensor->DataPtr());
  for (size_t i = 0; i < size; ++i) dst[i] += rate * src[i];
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

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDUpdate)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
