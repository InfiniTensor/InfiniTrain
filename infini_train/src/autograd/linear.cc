#include "infini_train/include/autograd/linear.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace linear {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                bool transpose,
                                const std::shared_ptr<Tensor> &bias) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "LinearForward"}, input, weight, transpose,
      bias);
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardInput"}, weight,
      grad_output, transpose, in_features, out_features, input_dims);
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardWeight"}, input,
      grad_output, transpose, in_features, out_features);
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_features) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardBias"}, grad_output,
      out_features);
}
}  // namespace linear

bool Linear::CanUseBf16GradOutput() const {
  return !bias_ && HasSingleConsumer() && !HasBackwardHooks();
}

bool Linear::SupportsStridedArgument(size_t index, const Tensor &input) const {
  if (index > 1 || !input.GetDevice().IsCUDA()) return false;
  return kernels::GetLinearLayout(input).leading_dim > 0;
}

bool Linear::SupportsStridedGradOutput(const Tensor &grad) const {
  return SupportsStridedArgument(0, grad);
}

std::vector<std::shared_ptr<Tensor>> Linear::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors.size() == 3 ? input_tensors[2] : nullptr;

  return {linear::Forward(input, weight, /*transpose=*/true, bias)};
}

void Linear::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  // grad_input needs weight, grad_weight needs input
  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});

  bias_ = input_tensors.size() == 3;
  in_features_ = weight->Dims()[1];
  out_features_ = weight->Dims()[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Linear::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const bool release_weight =
      IsExecutingBackward() && !HasBackwardHooks() && ctx_.OwnsSavedTensor(1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Linear::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];
  bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  bool need_grad_bias =
      bias_ && ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  auto gemm_grad = grad_output;
  if (need_grad_input && need_grad_weight &&
      grad_output->GetDevice().IsCUDA() && input->Dtype() == weight->Dtype() &&
      grad_output->Dtype() != weight->Dtype()) {
    // dX and dW consume the same compute-dtype buffer. db still reduces the
    // original gradient.
    gemm_grad = std::make_shared<Tensor>(grad_output->ToData(weight->Dtype()));
  }
  if (need_grad_input) {
    grad_input =
        linear::BackwardInput(weight, gemm_grad, /*transpose=*/true,
                              in_features_, out_features_, input_dims_);
  }
  // After dX has been queued on this stream, dW no longer needs the
  // private autocast copy. Leave shared parameters and saved hooks alone.
  if (release_weight && weight->GetDevice().IsCUDA()) {
    ctx_.ReleaseSavedTensor(1);
    saved_tensors[1].reset();
  }
  if (need_grad_weight) {
    std::shared_ptr<Tensor> buffer;
    if (!bias_ && !HasBackwardHooks() && input->GetDevice().IsCUDA() &&
        input->Dtype() == DataType::kBFLOAT16 &&
        gemm_grad->Dtype() == input->Dtype() && input->IsContiguous() &&
        gemm_grad->IsContiguous()) {
      auto leaf = std::dynamic_pointer_cast<AccumulateGrad>(InputFunction(1));
      if (leaf)
        buffer =
            leaf->TryAcquireGradBuffer(*input, {out_features_, in_features_});
    }
    if (buffer) {
      Dispatcher::Instance().Call<void>(
          {input->GetDevice().type(), "LinearAccumulateWeight"}, input,
          gemm_grad, buffer);
    } else {
      grad_weight = linear::BackwardWeight(input, gemm_grad, /*transpose=*/true,
                                           in_features_, out_features_);
    }
  }
  if (need_grad_bias) {
    grad_bias = linear::BackwardBias(grad_output, out_features_);
  }

  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  } else {
    return {grad_input, grad_weight};
  }
}
}  // namespace infini_train::autograd
