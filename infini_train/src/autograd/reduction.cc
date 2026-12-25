#include "infini_train/include/autograd/reduction.h"

#include <stdint.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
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

  LayoutPlan plan("Mean");
  plan.PlanLayout({{*input, LayoutRole::kRead}}, "MeanForward");
  const auto rank = static_cast<int64_t>(input->Dims().size());
  if (dim_ < -rank || dim_ >= rank || !input->NumElements() ||
      input->NumElements() > INT32_MAX)
    plan.Reject("unsupported_reduction_shape");
  if ((input->GetDevice().IsCPU() || layout_options_.shared_views) &&
      !IsFloatingPointDType(input->Dtype()))
    plan.Reject("unsupported_dtype");
  auto dense = plan.PrepareRead(input, 0);
  LayoutRead read(*dense);
  using Ptr = std::shared_ptr<Tensor>;
  auto result =
      Dispatcher::Instance()
          .GetKernel({input->GetDevice().type(), plan.Kernel()})
          .Call<Ptr, const Ptr &, int64_t, bool>(dense, dim_, keep_dim_);
  plan.Output(*result);
  return {result};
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

  LayoutPlan plan("Mean", true);
  plan.PlanLayout({{*grad_output, LayoutRole::kRead}}, "MeanBackward");
  auto shape = input_dims_;
  const auto rank = static_cast<int64_t>(shape.size());
  if (dim_ < -rank || dim_ >= rank) plan.Reject("invalid_axis");
  const auto axis = dim_ < 0 ? dim_ + rank : dim_;
  if (keep_dim_)
    shape[axis] = 1;
  else
    shape.erase(shape.begin() + axis);
  if (grad_output->Dims() != shape) plan.Reject("gradient_shape_mismatch");
  auto dense = plan.PrepareRead(grad_output, 0);
  LayoutRead read(*dense);
  using Ptr = std::shared_ptr<Tensor>;
  auto result =
      Dispatcher::Instance()
          .GetKernel({dense->GetDevice().type(), plan.Kernel()})
          .Call<Ptr, const Ptr &, const std::vector<int64_t> &, int64_t, bool>(
              dense, input_dims_, dim_, keep_dim_);
  plan.Output(*result);
  return {result};
}

std::vector<std::shared_ptr<Tensor>> Sum::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (layout_options_.shared_views) {
    const auto rank = static_cast<int64_t>(input->Dims().size());
    if (!rank || (dim_ != -1 && dim_ != rank - 1) ||
        input->NumElements() > INT32_MAX ||
        !IsFloatingPointDType(input->Dtype()))
      throw std::invalid_argument(
          "shared views require floating last-axis Sum");
    if (!input->NumElements()) {
      auto dims = input->Dims();
      if (keep_dim_)
        dims.back() = 1;
      else
        dims.pop_back();
      auto result =
          std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
      result->Fill(0.f);
      return {result};
    }
    LayoutPlan plan("Sum");
    plan.PlanLayout({{*input, LayoutRole::kRead}}, "SumForward");
    auto dense = plan.PrepareRead(input, 0);
    LayoutRead read(*dense);
    using Ptr = std::shared_ptr<Tensor>;
    auto result =
        Dispatcher::Instance()
            .GetKernel({input->GetDevice().type(), plan.Kernel()})
            .Call<Ptr, const Ptr &, int64_t, bool>(dense, dim_, keep_dim_);
    plan.Output(*result);
    return {result};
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

  if (layout_options_.shared_views) {
    if (std::find(input_dims_.begin(), input_dims_.end(), 0) !=
        input_dims_.end())
      return {std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                       grad_output->GetDevice())};
    LayoutPlan plan("Sum", true);
    plan.PlanLayout({{*grad_output, LayoutRole::kRead}}, "SumBackward");
    auto dense = plan.PrepareRead(grad_output, 0);
    LayoutRead read(*dense);
    using Ptr = std::shared_ptr<Tensor>;
    auto result = Dispatcher::Instance()
                      .GetKernel({dense->GetDevice().type(), plan.Kernel()})
                      .Call<Ptr, const Ptr &, const std::vector<int64_t> &,
                            int64_t, bool>(dense, input_dims_, dim_, keep_dim_);
    plan.Output(*result);
    return {result};
  }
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
