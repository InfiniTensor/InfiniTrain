#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const auto count = gradient->NumElements();
  const auto *src = static_cast<const float *>(gradient->DataPtr());
  auto *dst = static_cast<float *>(tensor->DataPtr());
  for (size_t idx = 0; idx < count; ++idx) {
    dst[idx] += rate * src[idx];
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

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       bool has_momentum_buffer) {
  CHECK(grad != nullptr);
  CHECK(param != nullptr);
  CHECK(grad->Dtype() == DataType::kFLOAT32);
  CHECK(param->Dtype() == DataType::kFLOAT32);
  const size_t count = grad->NumElements();
  CHECK_EQ(param->NumElements(), count);
  float *buf_data = nullptr;
  if (momentum != 0.0f) {
    CHECK(momentum_buffer != nullptr);
    CHECK(momentum_buffer->Dtype() == DataType::kFLOAT32);
    CHECK_EQ(momentum_buffer->NumElements(), count);
    buf_data = static_cast<float *>(momentum_buffer->DataPtr());
  }
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());

#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (count >= 32768)
#endif
  for (size_t idx = 0; idx < count; ++idx) {
    float direction = grad_data[idx];
    if (weight_decay != 0.0f) {
      direction += weight_decay * param_data[idx];
    }
    if (momentum != 0.0f) {
      if (has_momentum_buffer) {
        direction = momentum * buf_data[idx] + direction;
      }
      buf_data[idx] = direction;
    }
    param_data[idx] -= learning_rate * direction;
  }
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
