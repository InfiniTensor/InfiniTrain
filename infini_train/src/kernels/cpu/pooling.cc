#include "infini_train/src/kernels/common/pooling.h"

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
pooling::Params ParamsFor(const std::shared_ptr<Tensor> &input, int64_t oh,
                          int64_t ow, int64_t kernel = 0, int64_t stride = 0,
                          int64_t padding = 0) {
  return {input->Dims()[2], input->Dims()[3], oh, ow, kernel, stride, padding};
}

std::vector<int64_t> OutputDims(const std::shared_ptr<Tensor> &input,
                                int64_t oh, int64_t ow) {
  return {input->Dims()[0], input->Dims()[1], oh, ow};
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding) {
  const int64_t oh = (input->Dims()[2] + 2 * padding - kernel) / stride + 1;
  const int64_t ow = (input->Dims()[3] + 2 * padding - kernel) / stride + 1;
  const auto dims = OutputDims(input, oh, ow);
  auto output =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(dims, DataType::kINT64, input->GetDevice());
  const auto p = ParamsFor(input, oh, ow, kernel, stride, padding);
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  auto *idx = static_cast<int64_t *>(indices->DataPtr());
  for (int64_t i = 0; i < static_cast<int64_t>(output->NumElements()); ++i) {
    pooling::MaxForwardAt(x, y, idx, i, p);
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &indices,
    const std::shared_ptr<Tensor> &grad_output, int64_t kernel, int64_t stride,
    int64_t padding) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto p = ParamsFor(input, grad_output->Dims()[2],
                           grad_output->Dims()[3], kernel, stride, padding);
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *idx = static_cast<const int64_t *>(indices->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  for (int64_t i = 0; i < static_cast<int64_t>(input->NumElements()); ++i) {
    dx[i] = pooling::MaxBackwardAt(dy, idx, i, p);
  }
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t oh, int64_t ow) {
  auto output = std::make_shared<Tensor>(
      OutputDims(input, oh, ow), DataType::kFLOAT32, input->GetDevice());
  const auto p = ParamsFor(input, oh, ow);
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  for (int64_t i = 0; i < static_cast<int64_t>(output->NumElements()); ++i) {
    y[i] = pooling::AverageForwardAt(x, i, p);
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto p =
      ParamsFor(input, grad_output->Dims()[2], grad_output->Dims()[3]);
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  for (int64_t i = 0; i < static_cast<int64_t>(input->NumElements()); ++i) {
    dx[i] = pooling::AverageBackwardAt(dy, i, p);
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dForward,
                infini_train::kernels::cpu::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dBackward,
                infini_train::kernels::cpu::MaxPool2dBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU,
                AdaptiveAvgPool2dForward,
                infini_train::kernels::cpu::AdaptiveAvgPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU,
                AdaptiveAvgPool2dBackward,
                infini_train::kernels::cpu::AdaptiveAvgPool2dBackward)
