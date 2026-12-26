#include "infini_train/include/nn/modules/loss.h"

#include <limits>
#include <memory>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
class CompactCrossEntropy final : public autograd::CrossEntropy {
 public:
  // The forward kernel operates on FP32 as usual. Keep the temporary in
  // Forward so it expires before allocating a snapshot for backward.
  CompactCrossEntropy() : CrossEntropy("CompactCrossEntropyFunction") {}
  Tensors Forward(const Tensors &in) override {
    auto logits =
        std::make_shared<Tensor>(in.at(0)->CastValues(DataType::kFLOAT32));
    return CrossEntropy::Forward({logits, in.at(1)});
  }
  void SetupContext(const Tensors &in, const Tensors &) override {
    if (ctx_.needs_input_grad().empty()) return;
    auto snapshot = std::make_shared<Tensor>(
        in.at(0)->Dims(), in.at(0)->Dtype(), in.at(0)->GetDevice());
    snapshot->CopyFrom(*in.at(0));
    ctx_.SaveForBackward({snapshot, in.at(1)});
  }
  Tensors Backward(const Tensors &grads) override {
    const auto saved = ctx_.GetSavedTensors();
    const auto &logits = saved.at(0);
    const auto &dy = grads.at(0);
    auto kernel = dy->Dtype() == DataType::kFLOAT32
                      ? "CrossEntropyBackwardBF16ToFP32"
                      : "CrossEntropyBackward";
    // Nonstandard gradients supplied explicitly to Backward retain the
    // original FP32-snapshot conversion sequence.
    auto source =
        dy->Dtype() == DataType::kFLOAT32
            ? logits
            : std::make_shared<Tensor>(logits->CastValues(DataType::kFLOAT32));
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {logits->GetDevice().type(), kernel}, source, saved.at(1), dy),
            nullptr};
  }
};
}  // namespace
std::vector<std::shared_ptr<Tensor>> CrossEntropyLoss::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto &input = input_tensors.at(0);
  const auto &target = input_tensors.at(1);
  const auto ac = GetCurrentAutocastContext();
  const bool compact =
      ac.enabled && ac.device_type == input->GetDevice().type() &&
      input->Dtype() == DataType::kBFLOAT16 &&
      target->GetDevice() == input->GetDevice() &&
      (target->Dtype() == DataType::kINT64 ||
       target->Dtype() == DataType::kUINT8) &&
      input->Dims().size() >= 2 && input->NumElements() &&
      input->NumElements() <= std::numeric_limits<int>::max() &&
      target->NumElements() == input->NumElements() / input->Dims().back() &&
      !autograd::FunctionCtx::HasSavedTensorHooks() &&
      Dispatcher::Instance().HasKernel(
          {input->GetDevice().type(), "CrossEntropyBackwardBF16ToFP32"});
  if (compact) {
    layout::Report("CrossEntropy", *input,
                   "private BF16 snapshot for FP32 backward");
    return std::make_shared<CompactCrossEntropy>()->Apply(input_tensors);
  }
  return std::make_shared<autograd::CrossEntropy>()->Apply(input_tensors);
}
}  // namespace infini_train::nn
