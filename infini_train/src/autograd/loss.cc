#include "infini_train/include/autograd/loss.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/cuda_options.h"

namespace infini_train::autograd {

namespace {
bool MacaCompactLoss() {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_COMPACT_CE");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}

// The provider returns one FP32 mean per launch. Preserve each row's FP32
// max, exp and target reduction. Accumulate weighted means in double. The
// grouping may change the last bits of the reported scalar loss.
std::shared_ptr<Tensor> MacaTiledLoss(const std::shared_ptr<Tensor> &logits,
                                      const std::shared_ptr<Tensor> &targets) {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_TILE_CE");
    return flag && std::string_view(flag) == "1";
  }();
  const int64_t cols = logits->Dims().back();
  const int64_t rows = targets->NumElements();
  if (!enabled || rows < 2) return nullptr;
  const auto device = logits->GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const int64_t part = (rows + 1) / 2;
  double total = 0;
  for (int64_t start = 0; start < rows; start += part) {
    const int64_t count = std::min(part, rows - start);
    const auto input = logits->AsStridedInternal(
        {count, cols}, {cols, 1}, logits->StorageOffset() + start * cols);
    const auto target = targets->AsStridedInternal(
        {count}, {1}, targets->StorageOffset() + start);
    auto cast = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Cast"}, input, DataType::kFLOAT32);
    auto loss = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "CrossEntropyForward"}, cast, target);
    const auto host = loss->To(Device());
    impl->SynchronizeStream(impl->GetStream(device));
    total += static_cast<double>(*static_cast<const float *>(host.DataPtr())) *
             count;
  }
  const float value = static_cast<float>(total / rows);
  Tensor host(&value, {}, DataType::kFLOAT32, Device());
  auto result = std::make_shared<Tensor>(host.To(device));
  impl->SynchronizeStream(impl->GetStream(device));
  return result;
}

// MACA computes the row reduction in FP32 for both input dtypes. Only the
// final gradient store differs. A scalar that would be rounded by BF16 must
// keep the original path, even with a single bias-free BF16 consumer.
bool ExactBFloat16Scale(const std::shared_ptr<Tensor> &grad) {
  if (grad->Dtype() != DataType::kFLOAT32 || !grad->Dims().empty())
    return false;
  const auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const auto host = grad->To(Device());
  impl->SynchronizeStream(impl->GetStream(device));
  const float value = *static_cast<const float *>(host.DataPtr());
  return (std::isnormal(value) || value == 0.0f) &&
         (std::bit_cast<uint32_t>(value) & 0xffffu) == 0;
}
}  // namespace

CompactCrossEntropy::CompactCrossEntropy() : Function(kType) {}

bool CompactCrossEntropy::Supports(const Tensor &logits, const Tensor &target) {
  static const bool enabled = ReadCudaOption("INFINITRAIN_CUDA_COMPACT_CE");
  const auto device = logits.GetDevice().type();
  const auto ac = GetCurrentAutocastContext();
  // Never replace a non-autocast BF16 loss (its output dtype is BF16).
  const bool fp32_loss = logits.Dtype() == DataType::kFLOAT32 ||
                         (ac.enabled && ac.device_type == device &&
                          logits.Dtype() == DataType::kBFLOAT16);
  const auto &shape = logits.Dims();
  if (logits.GetDevice().IsPrivateUse1() && MacaCompactLoss()) {
    return fp32_loss && logits.Dtype() == DataType::kBFLOAT16 &&
           ac.autocast_dtype == DataType::kBFLOAT16 &&
           logits.GetDevice() == target.GetDevice() && IsStridedViewMode() &&
           logits.IsContiguous() && target.IsContiguous() &&
           shape.size() >= 2 && logits.NumElements() > 0 &&
           logits.NumElements() <= std::numeric_limits<int>::max() &&
           target.NumElements() == logits.NumElements() / shape.back() &&
           (target.Dtype() == DataType::kINT64 ||
            target.Dtype() == DataType::kUINT8) &&
           core::GetPrivateUse1BackendName() == "maca" &&
           Dispatcher::Instance().HasKernel({device, "CrossEntropyForward"}) &&
           Dispatcher::Instance().HasKernel({device, "CrossEntropyBackward"});
  }
  return enabled && device == Device::DeviceType::kCUDA && fp32_loss &&
         IsStridedViewMode() && shape.size() >= 2 && logits.NumElements() &&
         shape.back() <= std::numeric_limits<int>::max() &&
         target.NumElements() <= std::numeric_limits<int>::max() &&
         target.NumElements() == logits.NumElements() / shape.back() &&
         (target.Dtype() == DataType::kINT64 ||
          target.Dtype() == DataType::kUINT8) &&
         Dispatcher::Instance().HasKernel(
             {device, "CompactCrossEntropyForward"}) &&
         Dispatcher::Instance().HasKernel(
             {device, "CompactCrossEntropyBackward"});
}

std::vector<std::shared_ptr<Tensor>> CompactCrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 2);
  using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  const auto device = inputs[0]->GetDevice().type();
  if (inputs[0]->GetDevice().IsPrivateUse1()) {
    if (auto loss = MacaTiledLoss(inputs[0], inputs[1])) return {loss};
    // Preserve the FP32 loss and the original batch reduction exactly. Only
    // the BF16 source has to remain live across the backward boundary.
    auto full = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Cast"}, inputs[0], DataType::kFLOAT32);
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "CrossEntropyForward"}, full, inputs[1])};
  }
  const auto [loss, stats] = Dispatcher::Instance().Call<Pair>(
      {device, "CompactCrossEntropyForward"}, inputs[0], inputs[1]);
  return {loss, stats};
}

void CompactCrossEntropy::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  if (inputs[0]->GetDevice().IsPrivateUse1()) {
    ctx_.SaveForBackward({inputs[0], inputs[1]});
    return;
  }
  ctx_.MarkNonDifferentiable({outputs[1]});
  ctx_.SaveForBackward({inputs[0], inputs[1], outputs[1]});
}

std::vector<std::shared_ptr<Tensor>> CompactCrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  const auto device = saved.at(0)->GetDevice().type();
  if (saved[0]->GetDevice().IsPrivateUse1()) {
    CHECK_EQ(saved.size(), 2);
    auto scale = grad_outputs.at(0);
    if (Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(0)) &&
        ExactBFloat16Scale(scale)) {
      scale = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "Cast"}, scale, DataType::kBFLOAT16);
    }
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "CrossEntropyBackward"}, saved[0], saved[1], scale),
            nullptr};
  }
  CHECK_EQ(saved.size(), 3);
  if (grad_outputs.at(0)->Dtype() != DataType::kFLOAT32) {
    // A mixed-dtype parent can supply a non-FP32 cotangent. Preserve the
    // original backward's conversion and reduction in that dtype.
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "CrossEntropyBackward"}, saved[0], saved[1],
                grad_outputs[0]),
            nullptr};
  }
  const bool fuse_cast =
      saved[0]->Dtype() == DataType::kBFLOAT16 &&
      Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(0));
  auto grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CompactCrossEntropyBackward"}, saved[0], saved[1], saved[2],
      grad_outputs[0], fuse_cast);
  return {grad, nullptr};
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyForward"}, input, target)};
}

void CrossEntropy::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];
  ctx_.SaveForBackward({input, target});
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &target = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyBackward"}, input, target, grad_output);
  return {grad_input, nullptr};
}
}  // namespace infini_train::autograd
