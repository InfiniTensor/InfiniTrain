#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();
constexpr auto kCrossEntropyCapabilities = DtypeCapabilities(
    false,
    AllowedDtypes<DataType::kFLOAT32, DataType::kUINT8, DataType::kINT64>());

int64_t CheckInputs(const Tensor &input, const Tensor &target) {
  const auto &dims = input.Dims();
  if (input.Dtype() != DataType::kFLOAT32 || dims.size() < 2 ||
      dims.back() == 0) {
    throw std::invalid_argument("CrossEntropy requires FP32 logits [..., C]");
  }
  if (target.Dtype() != DataType::kUINT8 &&
      target.Dtype() != DataType::kINT64) {
    throw std::invalid_argument("CrossEntropy requires UINT8 or INT64 labels");
  }
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});
  if (target.NumElements() != static_cast<size_t>(bs)) {
    throw std::invalid_argument("CrossEntropy requires one label per row");
  }
  return bs;
}

int64_t TargetIndex(const Tensor &target, int64_t i, int64_t num_classes) {
  const int64_t index = target.Dtype() == DataType::kUINT8
                            ? static_cast<const uint8_t *>(target.DataPtr())[i]
                            : static_cast<const int64_t *>(target.DataPtr())[i];
  if (index < 0 || index >= num_classes) {
    throw std::out_of_range("CrossEntropy label outside class range");
  }
  return index;
}

}  // namespace

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const int64_t bs = CheckInputs(*input, *target);
  const int64_t num_classes = input->Dims().back();

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  static_cast<float *>(output->DataPtr())[0] = 0.0f;
  for (int64_t i = 0; i < bs; ++i) {
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(
          max_logit,
          static_cast<const float *>(input->DataPtr())[i * num_classes + j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += exp(
          static_cast<const float *>(input->DataPtr())[i * num_classes + j] -
          max_logit);
    }
    const auto label = TargetIndex(*target, i, num_classes);
    const auto logit =
        static_cast<const float *>(input->DataPtr())[i * num_classes + label];
    static_cast<float *>(output->DataPtr())[0] -=
        log(exp(logit - max_logit) / sum_exp);
  }
  static_cast<float *>(output->DataPtr())[0] /= bs;
  return {output};
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const int64_t bs = CheckInputs(*input, *target);
  const int64_t num_classes = input->Dims().back();

  if (grad_output->Dtype() != DataType::kFLOAT32 ||
      !grad_output->Dims().empty()) {
    throw std::invalid_argument("CrossEntropy requires a scalar FP32 gradient");
  }
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  std::vector<float> softmax(bs * num_classes, 0.0f);
  for (int64_t i = 0; i < bs; ++i) {
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(
          max_logit,
          static_cast<const float *>(input->DataPtr())[i * num_classes + j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += exp(
          static_cast<const float *>(input->DataPtr())[i * num_classes + j] -
          max_logit);
    }
    for (int64_t j = 0; j < num_classes; ++j) {
      const auto idx = i * num_classes + j;
      softmax[idx] =
          exp(static_cast<const float *>(input->DataPtr())[idx] - max_logit) /
          sum_exp;
    }
  }
  for (int64_t i = 0; i < bs; ++i) {
    const auto target_idx = TargetIndex(*target, i, num_classes);
    for (int64_t j = 0; j < num_classes; ++j) {
      const auto idx = i * num_classes + j;
      static_cast<float *>(grad_input->DataPtr())[idx] =
          static_cast<const float *>(grad_output->DataPtr())[0] *
          (softmax[idx] - (j == target_idx ? 1.0f : 0.0f)) / bs;
    }
  }
  return {grad_input};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CROSS_ENTROPY_KERNEL(kernel_name)     \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name,             \
      infini_train::kernels::cpu::kCrossEntropyCapabilities)

REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

#undef REGISTER_CPU_CROSS_ENTROPY_KERNEL
