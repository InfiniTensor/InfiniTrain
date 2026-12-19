#include "infini_train/include/autograd/reduction.h"

#include <stdint.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Mean::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MeanForward"}, input, dim_, keep_dim_)};
}

void Mean::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Mean::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MeanBackward"}, grad_output, input_dims_, dim_, keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Sum::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  std::optional<LayoutRead> read;
  if (layout_options_.shared_views) {
    const auto rank = static_cast<int64_t>(input->Dims().size());
    if (!rank || (dim_ != -1 && dim_ != rank - 1) || !input->NumElements() ||
        input->NumElements() > INT32_MAX)
      throw std::invalid_argument(
          "shared views require a nonempty last-axis Sum");
    read.emplace(*input);
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SumForward"}, input, dim_, keep_dim_)};
}

void Sum::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sum::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SumBackward"}, grad_output, input_dims_, dim_, keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Max::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxForward"}, input, dim_, keep_dim_)};
}

void Max::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({input, output});
}

std::vector<std::shared_ptr<Tensor>> Max::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &grad_output = grad_outputs[0];
  const auto &input = saved_tensors[0];
  const auto &reduced = saved_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxBackward"}, grad_output, input, reduced, dim_, keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Min::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MinForward"}, input, dim_, keep_dim_)};
}

void Min::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({input, output});
}

std::vector<std::shared_ptr<Tensor>> Min::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &grad_output = grad_outputs[0];
  const auto &input = saved_tensors[0];
  const auto &reduced = saved_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MinBackward"}, grad_output, input, reduced, dim_, keep_dim_)};
}
}  // namespace infini_train::autograd
