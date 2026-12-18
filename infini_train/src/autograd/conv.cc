#include "infini_train/include/autograd/conv.h"

#include <array>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2u || input_tensors.size() == 3u)
      << "Conv2d expects 2 (input, weight) or 3 (input, weight, bias) inputs, "
         "got "
      << input_tensors.size();
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  CHECK(input != nullptr) << "Conv2d: input tensor must not be null";
  CHECK(weight != nullptr) << "Conv2d: weight tensor must not be null";
  CHECK(input->IsContiguous()) << "Conv2d requires contiguous 4D input";
  CHECK(weight->IsContiguous()) << "Conv2d requires contiguous 4D weight";
  std::shared_ptr<Tensor> bias = nullptr;
  if (input_tensors.size() == 3u) {
    CHECK(input_tensors[2] != nullptr)
        << "Conv2d: bias tensor must not be null";
    bias = input_tensors[2];
    CHECK(bias->IsContiguous()) << "Conv2d requires contiguous 1D bias";
  }

  CHECK(IsFloatingPointDType(input->Dtype()))
      << "Conv2d: input must be a floating-point tensor";
  CHECK(weight->GetDevice() == input->GetDevice())
      << "Conv2d: weight must be on the same device as input";
  CHECK(weight->Dtype() == input->Dtype())
      << "Conv2d: weight dtype must match input dtype";
  if (bias != nullptr) {
    CHECK(bias->GetDevice() == input->GetDevice())
        << "Conv2d: bias must be on the same device as input";
    CHECK(bias->Dtype() == input->Dtype())
        << "Conv2d: bias dtype must match input dtype";
  }

  nn::ValidateAndComputeConv2dOutputShape(
      input->Dims(), weight->Dims(), bias,
      std::array<int64_t, 2>{stride_.first, stride_.second},
      std::array<int64_t, 2>{padding_.first, padding_.second},
      std::array<int64_t, 2>{dilation_.first, dilation_.second}, groups_);

  const auto device_type = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "Conv2dForward"}, input, weight, bias, stride_.first,
      stride_.second, padding_.first, padding_.second, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  CHECK(input_tensors.size() == 2u || input_tensors.size() == 3u);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  const bool need_input =
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1u && ctx_.needs_input_grad()[1];

  // grad_input depends on weight; grad_weight depends on input.
  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});

  has_bias_ = (input_tensors.size() == 3u);
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2u);
  CHECK_EQ(grad_outputs.size(), 1u);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Conv2d::Backward";
  const bool need_grad_input = ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1u && ctx_.needs_input_grad()[1];
  const bool need_grad_bias = has_bias_ &&
                              ctx_.needs_input_grad().size() > 2u &&
                              ctx_.needs_input_grad()[2];

  const auto device_type = grad_output->GetDevice().type();
  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  if (need_grad_input && need_grad_weight) {
    CHECK(input != nullptr && weight != nullptr);
    std::tie(grad_input, grad_weight) =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device_type, "Conv2dBackward"}, grad_output, input, weight,
                stride_.first, stride_.second, padding_.first, padding_.second,
                groups_);
  } else if (need_grad_input) {
    CHECK(weight != nullptr);
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "Conv2dBackwardInput"}, grad_output, weight, input_dims_,
        stride_.first, stride_.second, padding_.first, padding_.second,
        groups_);
  } else if (need_grad_weight) {
    CHECK(input != nullptr);
    grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "Conv2dBackwardWeight"}, grad_output, input, weight_dims_,
        stride_.first, stride_.second, padding_.first, padding_.second,
        groups_);
  }
  if (need_grad_bias) {
    grad_bias = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "Conv2dBackwardBias"}, grad_output);
  }

  if (has_bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
