#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using RowChunk = std::array<float, 4>;

RowChunk Exp(RowChunk values) {
  for (auto &value : values) value = std::exp(value);
  return values;
}
float Log(float x) { return std::log(x); }
struct RowNormalizer {
  float maximum, log_sum;
};
RowNormalizer Normalize(const float *row, int width) {
  const float maximum = *std::max_element(row, row + width);
  RowChunk sum{};
  for (int start = 0; start < width; start += 4) {
    RowChunk shifted{};
    int count = std::min(4, width - start);
    for (int i = 0; i < count; ++i) shifted[i] = row[start + i] - maximum;
    auto terms = Exp(shifted);
    for (int i = 0; i < count; ++i) sum[i] += terms[i];
  }
  return {maximum, Log((sum[0] + sum[2]) + (sum[1] + sum[3]))};
}
int64_t Label(const Tensor &target, int row, int width) {
  int64_t label = target.Dtype() == DataType::kINT64
                      ? static_cast<const int64_t *>(target.DataPtr())[row]
                      : static_cast<const uint8_t *>(target.DataPtr())[row];
  CHECK_GE(label, 0);
  CHECK_LT(label, width);
  return label;
}
int CheckBatch(const Tensor &input, const Tensor &target) {
  CHECK_GE(input.Dims().size(), 2);
  CHECK(input.Dtype() == DataType::kFLOAT32);
  CHECK(target.Dtype() == DataType::kINT64 ||
        target.Dtype() == DataType::kUINT8);
  int width = input.Dims().back();
  CHECK_GT(width, 0);
  CHECK_EQ(input.NumElements() / width, target.NumElements());
  return width;
}
}  // namespace
std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const int width = CheckBatch(*input, *target), n = target->NumElements();
  const auto *row = static_cast<const float *>(input->DataPtr());
  double total = 0;
  for (int b = 0; b < n; ++b, row += width) {
    auto norm = Normalize(row, width);
    total -= ((row[Label(*target, b, width)] - norm.maximum) - norm.log_sum);
  }
  auto loss =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  *static_cast<float *>(loss->DataPtr()) = total / n;
  return loss;
}
std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const int width = CheckBatch(*input, *target), n = target->NumElements();
  CHECK(grad_output->Dims().empty());
  const float scale = *static_cast<const float *>(grad_output->DataPtr()) / n;
  const auto *row = static_cast<const float *>(input->DataPtr());
  auto grad = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto *dst = static_cast<float *>(grad->DataPtr());
  for (int b = 0; b < n; ++b, row += width, dst += width) {
    auto norm = Normalize(row, width);
    auto label = Label(*target, b, width);
    for (int start = 0; start < width; start += 4) {
      RowChunk logp{};
      int count = std::min(4, width - start);
      for (int i = 0; i < count; ++i)
        logp[i] = (row[start + i] - norm.maximum) - norm.log_sum;
      auto probs = Exp(logp);
      for (int i = 0; i < count; ++i)
        dst[start + i] = probs[i] * scale - (start + i == label ? scale : 0.f);
    }
  }
  return grad;
}
REGISTER_KERNEL(Device::DeviceType::kCPU, CrossEntropyForward,
                CrossEntropyForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, CrossEntropyBackward,
                CrossEntropyBackward)
}  // namespace infini_train::kernels::cpu
