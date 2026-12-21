#include "infini_train/include/autograd/loss.h"

#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
CrossEntropy::CrossEntropy() : Function(kType) {}

void CrossEntropy::AutocastInputs(
    std::vector<std::shared_ptr<Tensor>> &inputs) {
  auto &logits = inputs[0];
  const auto device = logits->GetDevice().type();
  const auto &dispatcher = Dispatcher::Instance();
  compact_autocast_ =
      GetCurrentAutocastContext().enabled &&
      logits->Dtype() == DataType::kBFLOAT16 && !LayoutConfig::Forced() &&
      !LayoutConfig::LegacyViews() && LayoutConfig::CompactAutocastCE() &&
      dispatcher.HasKernel({device, "CrossEntropyAutocastForward"}) &&
      dispatcher.HasKernel({device, "CrossEntropyAutocastBackward"});
  if (!compact_autocast_) {
    Function::AutocastInputs(inputs);
    return;
  }

  // Function::Apply takes inputs by const reference. The caller still owns
  // the logits, and Tensor has no copy-on-write for in-place mutations.
  // Preserve the FP32 cast's isolation with a BF16 snapshot (1.22 GiB at
  // B=80, T=64, V=128256). CrossEntropyAutocastBackward needs both the saved
  // logits and a BF16 input gradient live at the start of backward anyway.
  if (!GradMode::IsEnabled() && !GradMode::PropagateRequiresGrad()) return;
  NoGradGuard no_grad;
  if (!logits->IsContiguous()) {
    logits = logits->Contiguous();
  } else {
    auto snapshot = std::make_shared<Tensor>(logits->Dims(), logits->Dtype(),
                                             logits->GetDevice());
    snapshot->CopyFrom(*logits);
    logits = std::move(snapshot);
  }
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, compact_autocast_ ? "CrossEntropyAutocastForward"
                                 : "CrossEntropyForward"},
      input, target)};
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
      {device, compact_autocast_ ? "CrossEntropyAutocastBackward"
                                 : "CrossEntropyBackward"},
      input, target, grad_output);
  return {grad_input, nullptr};
}
}  // namespace infini_train::autograd
