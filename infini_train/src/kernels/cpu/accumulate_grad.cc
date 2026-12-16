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
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  for (int64_t idx = 0; idx < gradient->NumElements(); ++idx) {
    static_cast<float *>(tensor->DataPtr())[idx] +=
        rate * static_cast<const float *>(gradient->DataPtr())[idx];
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       int64_t t) {
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());
  float *buf_data = momentum_buffer != nullptr
                        ? static_cast<float *>(momentum_buffer->DataPtr())
                        : nullptr;
  const int64_t numel = static_cast<int64_t>(grad->NumElements());

#pragma omp parallel for if (numel >= 4096)
  for (int64_t idx = 0; idx < numel; ++idx) {
    float d_p = grad_data[idx];
    if (weight_decay != 0.0f) {
      d_p += weight_decay * param_data[idx];
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      if (t == 1) {
        buf_data[idx] = d_p;
      } else {
        // Match SGD's buf.mul_(momentum).add_(d_p): round the product
        // before the addition, even when FMA contraction is enabled.
#if defined(FP_FAST_FMAF) || defined(__FMA__)
        const float scaled = std::fma(momentum, buf_data[idx], 0.0f);
#else
        const float scaled = momentum * buf_data[idx];
#endif
        buf_data[idx] = scaled + d_p;
      }
      d_p = buf_data[idx];
    }
    param_data[idx] -= learning_rate * d_p;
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

  const size_t numel = grad->NumElements();
#pragma omp parallel for if (numel >= 4096)
  for (size_t idx = 0; idx < numel; ++idx) {
    m_data[idx] = beta1 * m_data[idx] + (1 - beta1) * grad_data[idx];
    v_data[idx] =
        beta2 * v_data[idx] + (1 - beta2) * grad_data[idx] * grad_data[idx];

    const float m_hat = m_data[idx] / bias_correction_m;
    const float v_hat = v_data[idx] / bias_correction_v;

    param_data[idx] -= learning_rate * m_hat / (std::sqrt(v_hat) + eps);
  }
}

void UnscaleGradAndCheckInf(const std::shared_ptr<Tensor> &grad,
                            float inv_scale,
                            const std::shared_ptr<Tensor> &found_inf) {
  CHECK(grad != nullptr);
  CHECK(found_inf != nullptr);
  CHECK_EQ(static_cast<int>(grad->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(found_inf->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_GE(found_inf->NumElements(), 1U);

  const int64_t numel = static_cast<int64_t>(grad->NumElements());
  float *grad_data = static_cast<float *>(grad->DataPtr());
  int has_nonfinite = 0;

#pragma omp parallel for if (numel >= 4096) reduction(| : has_nonfinite)
  for (int64_t idx = 0; idx < numel; ++idx) {
    const float raw = grad_data[idx];
    const float val = raw * inv_scale;
    if (!std::isfinite(raw) || !std::isfinite(val)) {
      has_nonfinite = 1;
    } else {
      grad_data[idx] = val;
    }
  }
  if (has_nonfinite != 0) {
    static_cast<float *>(found_inf->DataPtr())[0] = 1.0f;
  }
}

void SGDAccumulateGradBatch(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *momentum_buffers,
    float learning_rate, float momentum, float weight_decay, int64_t t) {
  CHECK(grads != nullptr);
  CHECK(params != nullptr);
  CHECK(momentum_buffers != nullptr);
  CHECK_EQ(grads->size(), params->size());
  CHECK_EQ(grads->size(), momentum_buffers->size());
  for (size_t i = 0; i < grads->size(); ++i) {
    SGDAccumulateGrad((*grads)[i], (*params)[i], (*momentum_buffers)[i],
                      learning_rate, momentum, weight_decay, t);
  }
}

void UnscaleGradsAndCheckInfBatch(
    const std::vector<std::shared_ptr<Tensor>> *grads, float inv_scale,
    const std::shared_ptr<Tensor> &found_inf) {
  CHECK(grads != nullptr);
  for (const auto &grad : *grads) {
    UnscaleGradAndCheckInf(grad, inv_scale, found_inf);
  }
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradBatch)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(UnscaleGradAndCheckInf)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(UnscaleGradsAndCheckInfBatch)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
