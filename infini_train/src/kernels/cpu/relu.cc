#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
void CheckReLUTensor(const std::shared_ptr<Tensor> &tensor) {
  DCHECK(tensor != nullptr);
  DCHECK(tensor->GetDevice().type() == Device::DeviceType::kCPU);
  DCHECK(tensor->IsContiguous());
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
}
// The kernels read disjoint elements and write a freshly allocated tensor.
template <typename Fn>
void ForEachActivationElement(size_t size, Fn fn) {
#ifdef USE_OMP
#pragma omp parallel for simd schedule(static) if (size >= 131072)
#endif
  for (size_t i = 0; i < size; ++i) fn(i);
}
}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CheckReLUTensor(input);
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  ForEachActivationElement(input->NumElements(), [&](size_t i) {
    // Use the same threshold convention as PyTorch (preserve input NaN).
    y[i] = x[i] <= 0.0f ? 0.0f : x[i];
  });
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  CheckReLUTensor(grad_output);
  CheckReLUTensor(output);
  CHECK(grad_output->Dims() == output->Dims());
  DCHECK(grad_output->GetDevice() == output->GetDevice());
  auto grad_input = std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32,
                                             output->GetDevice());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *y = static_cast<const float *>(output->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  ForEachActivationElement(output->NumElements(), [&](size_t i) {
    dx[i] = y[i] <= 0.0f ? 0.0f : dy[i];
  });
  return grad_input;
}
std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CheckReLUTensor(input);
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  ForEachActivationElement(input->NumElements(), [&](size_t i) {
    // Use the same threshold convention as PyTorch (preserve input NaN).
    y[i] = x[i] <= 0.0f ? 0.0f : std::min(x[i], 6.0f);
  });
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output) {
  CheckReLUTensor(grad_output);
  CheckReLUTensor(output);
  CHECK(grad_output->Dims() == output->Dims());
  DCHECK(grad_output->GetDevice() == output->GetDevice());
  auto grad_input = std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32,
                                             output->GetDevice());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *y = static_cast<const float *>(output->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  ForEachActivationElement(output->NumElements(), [&](size_t i) {
    dx[i] = (y[i] <= 0.0f || y[i] >= 6.0f) ? 0.0f : dy[i];
  });
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLUForward,
                infini_train::kernels::cpu::ReLUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLUBackward,
                infini_train::kernels::cpu::ReLUBackward)

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLU6Forward,
                infini_train::kernels::cpu::ReLU6Forward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, ReLU6Backward,
                infini_train::kernels::cpu::ReLU6Backward)
