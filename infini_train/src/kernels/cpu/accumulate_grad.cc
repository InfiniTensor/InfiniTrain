#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient->Dtype() == DataType::kFLOAT32 &&
        tensor->Dtype() == DataType::kFLOAT32);
  const float *src = static_cast<const float *>(gradient->DataPtr());
  float *dst = static_cast<float *>(tensor->DataPtr());
  const bool dense = tensor->IsContiguous();
  for (size_t idx = 0; idx < gradient->NumElements(); ++idx) {
    dst[dense ? idx : tensor->LogicalOffset(idx)] += rate * src[idx];
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  CHECK(grad->Dtype() == DataType::kFLOAT32 &&
        param->Dtype() == DataType::kFLOAT32 &&
        m->Dtype() == DataType::kFLOAT32 && v->Dtype() == DataType::kFLOAT32);
  const bool dense = param->IsContiguous();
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

    param_data[dense ? idx : param->LogicalOffset(idx)] -=
        learning_rate * m_hat / (std::sqrt(v_hat) + eps);
  }
}

using core::TensorAccessMode;
REGISTER_KERNEL_WITH_ACCESS(Device::DeviceType::kCPU, AccumulateGrad,
                            AccumulateGrad,
                            (std::vector{TensorAccessMode::kRead,
                                         TensorAccessMode::kRead,
                                         TensorAccessMode::kReadWrite}),
                            OperandLayout::kContiguous,
                            OperandLayout::kContiguous, OperandLayout::kIndexed)
REGISTER_KERNEL_WITH_ACCESS(
    Device::DeviceType::kCPU, AdamAccumulateGrad, AdamAccumulateGrad,
    (std::vector{TensorAccessMode::kRead, TensorAccessMode::kReadWrite,
                 TensorAccessMode::kReadWrite, TensorAccessMode::kReadWrite}),
    OperandLayout::kContiguous, OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cpu
