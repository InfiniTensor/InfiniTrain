#include "infini_train/include/autograd/linear.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/linear_validation.h"
#include "infini_train/src/kernels/common/strided_blas.h"

namespace infini_train::autograd {
namespace linear {
namespace {
const KernelFunction* FindLinearOut(
    Dispatcher::LookupKey key, const Tensor* dest,
    std::initializer_list<const Tensor*> operands) {
  const auto& dispatcher = Dispatcher::Instance();
  if (!dest || !dispatcher.HasKernel(key)) return nullptr;
  const auto& kernel = dispatcher.GetKernel(key);
  const auto& caps = kernel.Capabilities();
  if (!caps.MutatesArgument(0) || !caps.SupportsDtype(dest->Dtype()) ||
      (!dest->IsContiguous() && !caps.SupportsStridedArgument(0))) {
    return nullptr;
  }
  for (const auto* operand : operands) {
    if (operand && !caps.SupportsDtype(operand->Dtype())) return nullptr;
  }
  return &kernel;
}
}  // namespace

std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor>& input,
                                const std::shared_ptr<Tensor>& weight,
                                bool transpose,
                                const std::shared_ptr<Tensor>& bias) {
  if (!input) throw std::invalid_argument("Missing linear input");
#ifndef USE_CUDA
  if (kernels::common::ShouldUsePrivateUse1LinearGemm(
          input->GetDevice(), input->Dtype(), "LinearForward", 0)) {
    return kernels::common::LinearForward(input, weight, transpose, bias);
  }
#endif
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "LinearForward"}, input, weight, transpose,
      bias);
}

void ForwardInto(const std::shared_ptr<Tensor>& output,
                 const std::shared_ptr<Tensor>& input,
                 const std::shared_ptr<Tensor>& weight, bool transpose,
                 const std::shared_ptr<Tensor>& bias) {
  if (!input) throw std::invalid_argument("Missing linear input");
  const std::initializer_list<const Tensor*> operands = {
      input.get(), weight.get(), bias.get()};
  const auto* kernel = FindLinearOut(
      {input->GetDevice().type(), "LinearForwardOut"}, output.get(), operands);
  if (!kernel || LayoutConfig::Forced()) [[unlikely]] {
    const auto dims = detail::LinearOutputDims(input, weight, transpose, bias);
    detail::ValidateLinearDestination(output, dims, input->Dtype(), *input,
                                      operands);
  }
  if (kernel) {
    kernel->Call<void>(output, input, weight, transpose, bias);
    return;
  }
  output->CopyFrom(*Forward(input, weight, transpose, bias));
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor>& weight,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t>& input_dims) {
#ifndef USE_CUDA
  if (grad_output && weight &&
      kernels::common::ShouldUsePrivateUse1LinearGemm(
          grad_output->GetDevice(), weight->Dtype(), "LinearBackwardInput",
          1)) {
    return kernels::common::LinearBackwardInput(
        weight, grad_output, transpose, in_features, out_features, input_dims);
  }
#endif
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardInput"}, weight,
      grad_output, transpose, in_features, out_features, input_dims);
}

void BackwardInputInto(const std::shared_ptr<Tensor>& grad_input,
                       const std::shared_ptr<Tensor>& weight,
                       const std::shared_ptr<Tensor>& grad_output,
                       bool transpose, int64_t in_features,
                       int64_t out_features,
                       const std::vector<int64_t>& input_dims) {
  if (!grad_output) throw std::invalid_argument("Missing linear gradient");
  const std::initializer_list<const Tensor*> operands = {weight.get(),
                                                         grad_output.get()};
  const auto* kernel =
      FindLinearOut({grad_output->GetDevice().type(), "LinearBackwardInputOut"},
                    grad_input.get(), operands);
  if (!kernel || LayoutConfig::Forced()) [[unlikely]] {
    detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                    out_features, input_dims);
    detail::ValidateLinearDestination(grad_input, input_dims,
                                      detail::LinearInputGradDtype(weight),
                                      *grad_output, operands);
  }
  if (kernel) {
    kernel->Call<void>(grad_input, weight, grad_output, transpose, in_features,
                       out_features, input_dims);
    return;
  }
  grad_input->CopyFrom(*BackwardInput(weight, grad_output, transpose,
                                      in_features, out_features, input_dims));
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor>& input,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
#ifndef USE_CUDA
  if (grad_output && input &&
      kernels::common::ShouldUsePrivateUse1LinearGemm(
          grad_output->GetDevice(), input->Dtype(), "LinearBackwardWeight",
          0)) {
    return kernels::common::LinearBackwardWeight(input, grad_output, transpose,
                                                 in_features, out_features);
  }
#endif
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardWeight"}, input,
      grad_output, transpose, in_features, out_features);
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor>& grad_output,
                                     int64_t out_features) {
#ifndef USE_CUDA
  if (grad_output &&
      kernels::common::ShouldUsePrivateUse1LinearGemm(
          grad_output->GetDevice(), grad_output->Dtype(), "LinearBackwardBias",
          0) &&
      (!grad_output->NumElements() || !grad_output->IsContiguous() ||
       !Dispatcher::Instance().HasKernel(
           {grad_output->GetDevice().type(), "LinearBackwardBias"}))) {
    return kernels::common::LinearBackwardBias(grad_output, out_features);
  }
#endif
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardBias"}, grad_output,
      out_features);
}
}  // namespace linear

std::vector<std::shared_ptr<Tensor>> Linear::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto& input = input_tensors[0];
  const auto& weight = input_tensors[1];
  const auto& bias = input_tensors.size() == 3 ? input_tensors[2] : nullptr;

  return {linear::Forward(input, weight, /*transpose=*/true, bias)};
}

void Linear::SetupContext(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors,
    const std::vector<std::shared_ptr<Tensor>>&) {
  const auto& input = input_tensors[0];
  const auto& weight = input_tensors[1];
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
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto& input = saved_tensors[0];
  const auto& weight = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output = grad_outputs[0];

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

  // Only the opposite operand is saved for a single GEMM. Keep the
  // original gradient for the bias reduction, including bias-only backward.
  auto gemm_grad = grad_output;
  const auto& operand = need_grad_input ? weight : input;
  if (operand && (!input || !weight || input->Dtype() == weight->Dtype()) &&
      grad_output->Dtype() != operand->Dtype()) {
    gemm_grad = std::make_shared<Tensor>(grad_output->To(operand->Dtype()));
  }
  if (need_grad_bias) {
    grad_bias = linear::BackwardBias(grad_output, out_features_);
  }
  if (need_grad_input) {
    grad_input = linear::BackwardInput(weight, gemm_grad, true, in_features_,
                                       out_features_, input_dims_);
  }
  if (need_grad_weight) {
    ReleaseBackwardInputs(grad_outputs);
    saved_tensors[1].reset();
    grad_weight = linear::BackwardWeight(input, gemm_grad, true, in_features_,
                                         out_features_);
  }

  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  } else {
    return {grad_input, grad_weight};
  }
}
}  // namespace infini_train::autograd
