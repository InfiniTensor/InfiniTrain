#include "infini_train/include/autograd/loss.h"

#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];
  casted_input_.reset();
  logsumexp_.reset();

  const auto device = input->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  // Keep FP32 CrossEntropy on the exact forward/backward reduction path to
  // avoid 1-ULP exp(x - lse) vs exp(x - max) / sum_exp drift under Adam.
  const bool allow_fused_ce = !StrideFeedback::Instance().PureViewOnly() &&
                              input->Dtype() != DataType::kFLOAT32;
  const bool has_bwd_lse =
      allow_fused_ce && disp.HasKernel({device, "CrossEntropyBackwardWithLSE"});
  const bool promote_fp32 = GetCurrentAutocastContext().enabled &&
                            (input->Dtype() == DataType::kBFLOAT16 ||
                             input->Dtype() == DataType::kFLOAT16);
  using LossAndLse =
      std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  if (promote_fp32) {
    if (has_bwd_lse &&
        disp.HasKernel({device, "CrossEntropyForwardFP32OutWithLSE"})) {
      auto [loss, lse] = disp.Call<LossAndLse>(
          {device, "CrossEntropyForwardFP32OutWithLSE"}, input, target);
      logsumexp_ = std::move(lse);
      return {std::move(loss)};
    }
    if (allow_fused_ce &&
        disp.HasKernel({device, "CrossEntropyForwardFP32Out"})) {
      return {disp.Call<std::shared_ptr<Tensor>>(
          {device, "CrossEntropyForwardFP32Out"}, input, target)};
    }
    casted_input_ = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    if (has_bwd_lse && disp.HasKernel({device, "CrossEntropyForwardWithLSE"})) {
      auto [loss, lse] = disp.Call<LossAndLse>(
          {device, "CrossEntropyForwardWithLSE"}, casted_input_, target);
      logsumexp_ = std::move(lse);
      return {std::move(loss)};
    }
    return {disp.Call<std::shared_ptr<Tensor>>({device, "CrossEntropyForward"},
                                               casted_input_, target)};
  }

  if (has_bwd_lse && disp.HasKernel({device, "CrossEntropyForwardWithLSE"})) {
    auto [loss, lse] = disp.Call<LossAndLse>(
        {device, "CrossEntropyForwardWithLSE"}, input, target);
    logsumexp_ = std::move(lse);
    return {std::move(loss)};
  }
  return {disp.Call<std::shared_ptr<Tensor>>({device, "CrossEntropyForward"},
                                             input, target)};
}

void CrossEntropy::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  auto input = casted_input_ ? std::move(casted_input_) : input_tensors[0];
  casted_input_.reset();
  auto lse = std::move(logsumexp_);
  logsumexp_.reset();
  const auto &target = input_tensors[1];
  if (lse) {
    ctx_.SaveForBackward({std::move(input), target, std::move(lse)});
  } else {
    ctx_.SaveForBackward({std::move(input), target});
  }
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    std::optional<DataType> out_dtype) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK(saved_tensors.size() == 2 || saved_tensors.size() == 3);
  const auto &input = saved_tensors[0];
  const auto &target = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto device = input->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  std::shared_ptr<Tensor> grad_input;
  if (saved_tensors.size() == 3 && grad_output->Dtype() == DataType::kFLOAT32 &&
      out_dtype.has_value() &&
      (*out_dtype == DataType::kBFLOAT16 || *out_dtype == DataType::kFLOAT16) &&
      disp.HasKernel({device, "CrossEntropyBackwardWithLSEWithDtype"})) {
    const DataType target_dtype = *out_dtype;
    grad_input = disp.Call<std::shared_ptr<Tensor>>(
        {device, "CrossEntropyBackwardWithLSEWithDtype"}, input, target,
        saved_tensors[2], grad_output, target_dtype);
  } else if (saved_tensors.size() == 3 &&
             disp.HasKernel({device, "CrossEntropyBackwardWithLSE"})) {
    grad_input = disp.Call<std::shared_ptr<Tensor>>(
        {device, "CrossEntropyBackwardWithLSE"}, input, target,
        saved_tensors[2], grad_output);
  } else {
    grad_input = disp.Call<std::shared_ptr<Tensor>>(
        {device, "CrossEntropyBackward"}, input, target, grad_output);
  }
  return {grad_input, nullptr};
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, std::nullopt);
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, ConsumerGradInputDtype(0));
}
}  // namespace infini_train::autograd
