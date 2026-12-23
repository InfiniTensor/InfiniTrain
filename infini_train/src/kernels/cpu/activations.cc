#include <cstddef>
#include <memory>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input,
                                    bool capped) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    y[i] = x[i] <= 0.0f ? 0.0f : (capped && x[i] >= 6.0f ? 6.0f : x[i]);
  }
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(const std::shared_ptr<Tensor> &input,
                                     const std::shared_ptr<Tensor> &grad_output,
                                     bool capped) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    dx[i] = (x[i] <= 0.0f || (capped && x[i] >= 6.0f)) ? 0.0f : dy[i];
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLUForward,
                infini_train::kernels::cpu::ReLUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLUBackward,
                infini_train::kernels::cpu::ReLUBackward)
