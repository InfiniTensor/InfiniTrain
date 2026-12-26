#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gradient_update.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor>& gradient, float rate,
                    const std::shared_ptr<Tensor>& tensor) {
  const auto source = detail::PrepareGradientUpdate(gradient, tensor);
  const auto* grad_data = static_cast<const float*>(source->DataPtr());
  auto* data = static_cast<float*>(tensor->DataPtr());
  const size_t count = source->NumElements();
  if (source->IsContiguous() && tensor->IsContiguous()) {
#pragma omp parallel for
    for (size_t idx = 0; idx < count; ++idx) {
      data[idx] += rate * grad_data[idx];
    }
    return;
  }
#pragma omp parallel for
  for (size_t idx = 0; idx < count; ++idx) {
    const size_t grad_offset = source->ElementOffset(idx);
    const size_t offset = tensor->ElementOffset(idx);
    data[offset] += rate * grad_data[grad_offset];
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor>& grad,
                        const std::shared_ptr<Tensor>& param,
                        const std::shared_ptr<Tensor>& m,
                        const std::shared_ptr<Tensor>& v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const auto source = detail::PrepareAdamUpdate(grad, param, m, v);
  const float* grad_data = static_cast<const float*>(source->DataPtr());
  float* m_data = static_cast<float*>(m->DataPtr());
  float* v_data = static_cast<float*>(v->DataPtr());
  float* param_data = static_cast<float*>(param->DataPtr());

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);
  const auto update = [=](float g, float& p, float& first, float& second) {
    first = beta1 * first + (1 - beta1) * g;
    second = beta2 * second + (1 - beta2) * g * g;
    const float m_hat = first / bias_correction_m;
    const float v_hat = second / bias_correction_v;
    p -= learning_rate * m_hat / (std::sqrt(v_hat) + eps);
  };

  const size_t count = source->NumElements();
  if (source->IsContiguous() && param->IsContiguous() && m->IsContiguous() &&
      v->IsContiguous()) {
#pragma omp parallel for
    for (size_t idx = 0; idx < count; ++idx) {
      update(grad_data[idx], param_data[idx], m_data[idx], v_data[idx]);
    }
    return;
  }
#pragma omp parallel for
  for (size_t idx = 0; idx < count; ++idx) {
    const size_t grad_offset = source->ElementOffset(idx);
    const size_t param_offset = param->ElementOffset(idx);
    const size_t m_offset = m->ElementOffset(idx);
    const size_t v_offset = v->ElementOffset(idx);
    update(grad_data[grad_offset], param_data[param_offset], m_data[m_offset],
           v_data[v_offset]);
  }
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  AccumulateGrad,
                                  infini_train::kernels::cpu::AccumulateGrad,
                                  true, true, infini_train::MutatedArgs<2>())
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCPU, AdamAccumulateGrad,
    infini_train::kernels::cpu::AdamAccumulateGrad, true, true,
    infini_train::MutatedArgs<1, 2, 3>())
