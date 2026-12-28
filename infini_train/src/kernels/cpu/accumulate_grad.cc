#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <ostream>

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

// Mirrors torch.optim.SGD:
//   g = grad + weight_decay * param
//   buf = momentum * buf + (1 - dampening) * g        (first step: buf = g)
//   g   = g + momentum * buf  if nesterov else buf
//   param -= learning_rate * g
// `momentum_buffer` is unused (may be null) when momentum == 0.
void SgdAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float dampening,
                       float weight_decay, bool nesterov, bool first_step) {
  const int64_t num_elements = grad->NumElements();
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());
  float *buf_data = momentum_buffer
                        ? static_cast<float *>(momentum_buffer->DataPtr())
                        : nullptr;

  const bool use_momentum = momentum != 0.0f && buf_data != nullptr;
  const float one_minus_dampening = 1.0f - dampening;

#pragma omp parallel for
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    float g = grad_data[idx];
    if (weight_decay != 0.0f) {
      g += weight_decay * param_data[idx];
    }

    if (use_momentum) {
      if (first_step) {
        // PyTorch: the buffer is cloned from the (already decayed) gradient.
        buf_data[idx] = g;
      } else {
        buf_data[idx] = momentum * buf_data[idx] + one_minus_dampening * g;
      }
      g = nesterov ? g + momentum * buf_data[idx] : buf_data[idx];
    }

    param_data[idx] -= learning_rate * g;
  }
}

void UnscaleAndCheckInf(const std::shared_ptr<Tensor> &grad, float inv_scale,
                        const std::shared_ptr<Tensor> &found_inf) {
  CHECK(found_inf->Dtype() == DataType::kFLOAT32 &&
        found_inf->NumElements() == 1)
      << "UnscaleAndCheckInf expects a scalar FP32 found_inf tensor";
  const int64_t num_elements = grad->NumElements();
  float *flag_ptr = static_cast<float *>(found_inf->DataPtr());
  bool local_inf = false;

  switch (grad->Dtype()) {
    case DataType::kFLOAT32: {
      float *grad_data = static_cast<float *>(grad->DataPtr());
#pragma omp parallel for reduction(|| : local_inf)
      for (int64_t idx = 0; idx < num_elements; ++idx) {
        const float v = grad_data[idx] * inv_scale;
        grad_data[idx] = v;
        if (!std::isfinite(v)) {
          local_inf = true;
        }
      }
      break;
    }
    case DataType::kBFLOAT16: {
      auto *grad_data = static_cast<BF16 *>(grad->DataPtr());
#pragma omp parallel for reduction(|| : local_inf)
      for (int64_t idx = 0; idx < num_elements; ++idx) {
        const float v = static_cast<float>(grad_data[idx]) * inv_scale;
        const BF16 out(v);
        grad_data[idx] = out;
        if (!std::isfinite(v) || !std::isfinite(static_cast<float>(out))) {
          local_inf = true;
        }
      }
      break;
    }
    case DataType::kFLOAT16: {
      auto *grad_data = static_cast<FP16 *>(grad->DataPtr());
#pragma omp parallel for reduction(|| : local_inf)
      for (int64_t idx = 0; idx < num_elements; ++idx) {
        const float v = static_cast<float>(grad_data[idx]) * inv_scale;
        const FP16 out(v);
        grad_data[idx] = out;
        if (!std::isfinite(v) || !std::isfinite(static_cast<float>(out))) {
          local_inf = true;
        }
      }
      break;
    }
    default:
      LOG(FATAL) << "CPU UnscaleAndCheckInf: unsupported dtype "
                 << static_cast<int>(grad->Dtype());
  }
  if (local_inf) {
    flag_ptr[0] = 1.0f;
  }
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SgdAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(UnscaleAndCheckInf)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
