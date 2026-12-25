#include "infini_train/include/autograd/vision.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
template <typename... Args>
std::shared_ptr<Tensor> CallKernel(Device::DeviceType device, const char *name,
                                   Args &&...args) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, name}, std::forward<Args>(args)...);
}

// Layout validation lives at the autograd boundary so individual backend
// kernels can assume contiguous NCHW / OIHW buffers without duplicating checks.
std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &t) {
  if (t && t->GetDevice().type() == Device::DeviceType::kCPU) {
    CHECK(t->Dtype() == DataType::kFLOAT32)
        << "CPU vision operators require FP32";
  }
  if (t && !t->IsContiguous()) {
    return t->Contiguous();
  }
  return t;
}

void CheckWindow(int64_t kernel, int64_t stride, int64_t padding,
                 int64_t input) {
  CHECK_GT(kernel, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GE(input + 2 * padding, kernel) << "Kernel exceeds padded input";
}

std::shared_ptr<Tensor> MatchDtype(const std::shared_ptr<Tensor> &t,
                                   const std::shared_ptr<Tensor> &ref) {
  if (t && ref && t->Dtype() != ref->Dtype()) {
    return std::make_shared<Tensor>(t->To(ref->Dtype()));
  }
  return t;
}
}  // namespace

// ---------------------------------------------------------------- ReLU

std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguous(input_tensors[0]);
  return {CallKernel(input->GetDevice().type(), "ReluForward", input)};
}

void ReLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({EnsureContiguous(input_tensors[0])});
}

std::vector<std::shared_ptr<Tensor>> ReLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &saved = ctx_.GetSavedTensors();
  const auto &input = saved[0];
  const auto grad_output = MatchDtype(EnsureContiguous(grad_outputs[0]), input);
  return {CallKernel(grad_output->GetDevice().type(), "ReluBackward", input,
                     grad_output)};
}

// ---------------------------------------------------------------- ReLU6

std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguous(input_tensors[0]);
  return {CallKernel(input->GetDevice().type(), "Relu6Forward", input)};
}

void ReLU6::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({EnsureContiguous(input_tensors[0])});
}

std::vector<std::shared_ptr<Tensor>> ReLU6::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &saved = ctx_.GetSavedTensors();
  const auto &input = saved[0];
  const auto grad_output = MatchDtype(EnsureContiguous(grad_outputs[0]), input);
  return {CallKernel(grad_output->GetDevice().type(), "Relu6Backward", input,
                     grad_output)};
}

// ---------------------------------------------------------------- MaxPool2d

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguous(input_tensors[0]);
  CHECK_EQ(input->Dims().size(), 4);
  CheckWindow(kernel_h_, stride_h_, pad_h_, input->Dims()[2]);
  CheckWindow(kernel_w_, stride_w_, pad_w_, input->Dims()[3]);
  auto result =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {input->GetDevice().type(), "MaxPool2dForward"}, input, kernel_h_,
          kernel_w_, stride_h_, stride_w_, pad_h_, pad_w_);
  CHECK_EQ(result.size(), 2);
  // The argmax tensor is bookkeeping for backward, not a differentiable
  // output, so it must not enter the autograd graph.
  indices_ = result[1];
  return {result[0]};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_dims_ = input_tensors[0]->Dims();
  CHECK(indices_ != nullptr) << "MaxPool2d forward must produce argmax indices";
  ctx_.SaveForBackward({indices_});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &saved = ctx_.GetSavedTensors();
  const auto &indices = saved[0];
  const auto grad_output = EnsureContiguous(grad_outputs[0]);
  return {CallKernel(grad_output->GetDevice().type(), "MaxPool2dBackward",
                     grad_output, indices, input_dims_)};
}

// ------------------------------------------------------- AdaptiveAvgPool2d

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguous(input_tensors[0]);
  return {CallKernel(input->GetDevice().type(), "AdaptiveAvgPool2dForward",
                     input, output_h_, output_w_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output = EnsureContiguous(grad_outputs[0]);
  return {CallKernel(grad_output->GetDevice().type(),
                     "AdaptiveAvgPool2dBackward", grad_output, input_dims_)};
}

// ---------------------------------------------------------------- Conv2d

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto input = EnsureContiguous(input_tensors[0]);
  const auto weight = EnsureContiguous(input_tensors[1]);
  const auto bias =
      input_tensors.size() == 3 ? EnsureContiguous(input_tensors[2]) : nullptr;
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(weight->Dims().size(), 4);
  CHECK(weight->GetDevice() == input->GetDevice() &&
        weight->Dtype() == input->Dtype());
  if (bias) {
    CHECK(bias->GetDevice() == input->GetDevice() &&
          bias->Dtype() == input->Dtype());
    CHECK_EQ(bias->NumElements(), weight->Dims()[0]);
  }
  CheckWindow(weight->Dims()[2], stride_h_, pad_h_, input->Dims()[2]);
  CheckWindow(weight->Dims()[3], stride_w_, pad_w_, input->Dims()[3]);
  return {CallKernel(input->GetDevice().type(), "Conv2dForward", input, weight,
                     bias, stride_h_, stride_w_, pad_h_, pad_w_, dilation_h_,
                     dilation_w_, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto input = EnsureContiguous(input_tensors[0]);
  const auto weight = EnsureContiguous(input_tensors[1]);
  num_inputs_ = input_tensors.size();
  has_bias_ = input_tensors.size() == 3 && input_tensors[2] != nullptr;
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();

  const bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  // grad_input needs the weight, grad_weight needs the input.
  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &saved = ctx_.GetSavedTensors();
  const auto &input = saved[0];
  const auto &weight = saved[1];
  const auto &dtype_ref = weight ? weight : (input ? input : grad_outputs[0]);
  const auto grad_output =
      MatchDtype(EnsureContiguous(grad_outputs[0]), dtype_ref);
  const auto device = grad_output->GetDevice().type();

  // SetupContext saved the weight only when grad_input is needed, and the
  // input only when grad_weight is needed.
  std::shared_ptr<Tensor> grad_input;
  if (weight) {
    grad_input = CallKernel(device, "Conv2dBackwardInput", grad_output, weight,
                            input_dims_, stride_h_, stride_w_, pad_h_, pad_w_,
                            dilation_h_, dilation_w_, groups_);
  }
  std::shared_ptr<Tensor> grad_weight;
  if (input) {
    grad_weight = CallKernel(device, "Conv2dBackwardWeight", input, grad_output,
                             weight_dims_, stride_h_, stride_w_, pad_h_, pad_w_,
                             dilation_h_, dilation_w_, groups_);
  }
  std::shared_ptr<Tensor> grad_bias;
  if (has_bias_) {
    grad_bias =
        CallKernel(device, "Conv2dBackwardBias", grad_output, weight_dims_[0]);
  }
  std::vector<std::shared_ptr<Tensor>> grads{grad_input, grad_weight,
                                             grad_bias};
  grads.resize(num_inputs_, nullptr);
  return grads;
}

// ------------------------------------------------------------- BatchNorm2d

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 3);
  const auto input = EnsureContiguous(input_tensors[0]);
  CHECK_EQ(input->Dims().size(), 4);
  if (training_) {
    const auto &dims = input->Dims();
    CHECK_GT(dims[0] * dims[2] * dims[3], 1)
        << "BatchNorm2d training requires more than one value per channel";
  }
  for (size_t i = 1; i < input_tensors.size(); ++i) {
    if (const auto &param = input_tensors[i]) {
      CHECK(param->GetDevice() == input->GetDevice());
      CHECK_EQ(param->Dims().size(), 1);
      CHECK_EQ(param->Dims()[0], input->Dims()[1])
          << "BatchNorm2d channel mismatch";
    }
  }
  const auto weight = EnsureContiguous(input_tensors[1]);
  const auto bias = EnsureContiguous(input_tensors[2]);
  const auto running_mean =
      input_tensors.size() > 3 ? EnsureContiguous(input_tensors[3]) : nullptr;
  const auto running_var =
      input_tensors.size() > 4 ? EnsureContiguous(input_tensors[4]) : nullptr;

  auto result =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {input->GetDevice().type(), "BatchNorm2dForward"}, input, weight,
          bias, running_mean, running_var, training_, momentum_, eps_);
  CHECK_EQ(result.size(), 3);
  // Per-channel statistics are needed by backward but are not graph outputs.
  save_mean_ = result[1];
  save_invstd_ = result[2];
  return {result[0]};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto input = EnsureContiguous(input_tensors[0]);
  const auto weight = EnsureContiguous(input_tensors[1]);
  num_inputs_ = input_tensors.size();
  has_weight_ = weight != nullptr;
  has_bias_ = input_tensors.size() > 2 && input_tensors[2] != nullptr;
  input_dims_ = input->Dims();

  CHECK(save_mean_ != nullptr && save_invstd_ != nullptr)
      << "BatchNorm2d forward must produce per-channel statistics";
  ctx_.SaveForBackward({input, weight});
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &saved = ctx_.GetSavedTensors();
  const auto &input = saved[0];
  const auto &weight = saved[1];
  const auto grad_output = MatchDtype(EnsureContiguous(grad_outputs[0]), input);

  auto results =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {grad_output->GetDevice().type(), "BatchNorm2dBackward"}, grad_output,
          input, weight, save_mean_, save_invstd_, training_);
  CHECK_EQ(results.size(), 3);
  std::vector<std::shared_ptr<Tensor>> grads{results[0],
                                             has_weight_ ? results[1] : nullptr,
                                             has_bias_ ? results[2] : nullptr};
  // running_mean / running_var are buffers: they take the trailing slots with
  // no gradient.
  grads.resize(num_inputs_, nullptr);
  return grads;
}

}  // namespace infini_train::autograd
