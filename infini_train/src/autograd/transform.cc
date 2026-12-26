#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <stdexcept>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
bool CanExpandTo(const std::vector<int64_t> &shape,
                 const std::vector<int64_t> &target) {
  return shape.size() <= target.size() &&
         std::equal(
             shape.rbegin(), shape.rend(), target.rbegin(),
             [](int64_t from, int64_t to) { return from == 1 || from == to; });
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  original_ = input->Dims();
  if (sizes_.size() < original_.size())
    throw std::invalid_argument("expand cannot remove axes");
  // Newly prepended axes have no source size for a -1 request.
  const size_t leading = sizes_.size() - original_.size();
  auto result = sizes_;
  std::vector<int64_t> strides(result.size(), 0);
  for (size_t i = result.size(); i-- > 0;) {
    const int64_t old = i < leading ? 1 : original_[i - leading];
    if (result[i] == -1 && i >= leading) result[i] = old;
    if (result[i] < 0 || (old != 1 && old != result[i]))
      throw std::invalid_argument("incompatible expand dimensions");
    if (old == result[i]) {
      if (i >= leading)
        strides[i] = input->Strides()[i - leading];
      else if (i + 1 < result.size()) {
        // Empty views may have a large stride despite occupying no storage.
        if (result[i + 1] && strides[i + 1] > INT64_MAX / result[i + 1])
          throw std::invalid_argument("expand stride overflow");
        strides[i] = result[i + 1] * strides[i + 1];
      }
    }
  }
  layout::Report("Expand", *input, "shared storage");
  return {input->Alias(result, strides)};
}
std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  return {SumToShape(grads.at(0), original_)};
}

std::shared_ptr<Tensor> SumToShape(std::shared_ptr<Tensor> g,
                                   const std::vector<int64_t> &target) {
  if (!CanExpandTo(target, g->Dims()))
    throw std::invalid_argument("incompatible broadcast gradient shape");
  const size_t leading = g->Dims().size() - target.size();
  if (!g->NumElements()) {
    auto zeros = std::make_shared<Tensor>(target, g->Dtype(), g->GetDevice());
    if (zeros->NumElements()) zeros->Fill(0.f);
    return zeros;
  }
  for (size_t i = g->Dims().size(); i-- > 0;) {
    if (g->Dims()[i] == 1 || (i >= leading && target[i - leading] != 1))
      continue;
    // Expanding a singleton and repeating it have the same gradient.
    // One work item per result preserves the order of short broadcasts.
    const auto device = g->GetDevice().type();
    // The MACA repeat kernel computes the products of adjacent dimensions
    // with a 32-bit accumulator. Larger tensors keep the general sum path.
    const bool ordered = device == Device::DeviceType::kCUDA ||
                         (device == Device::DeviceType::kPrivateUse1 &&
                          g->NumElements() <= INT32_MAX);
    if (g->Dtype() == DataType::kFLOAT32 && g->IsContiguous() &&
        g->Dims()[i] <= 32 && ordered &&
        Dispatcher::Instance().HasKernel(
            {device, "RepeatInterleaveBackward"})) {
      auto shape = g->Dims();
      shape[i] = 1;
      g = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "RepeatInterleaveBackward"}, g, shape,
          static_cast<int64_t>(i));
    } else {
      g = g->Sum(i, true);
    }
  }
  return g->Reshape(target);
}

std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (!layout::LegacyViews()) {
    auto view = layout::Transpose(*input, dim0_, dim1_);
    layout::Report("Transpose", *view, "shared storage");
    return {view};
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeForward"}, input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  if (!layout::LegacyViews())
    return {layout::Transpose(*grad_output, dim0_, dim1_)};
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask_, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask_)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, input, repeat_, dim_)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "SplitForward"}, input, split_size_, dim_)};
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto device = grad_outputs[0]->GetDevice();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      grad_outputs)};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, input_tensors, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(input_tensors, dim_)};
}

void Concat::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  for (auto input : input_tensors) {
    input_dims_list_.push_back(input->Dims());
  }
}

std::vector<std::shared_ptr<Tensor>> Concat::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_output, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (!layout::LegacyViews()) {
    auto view = layout::Slice(*input, starts_, ends_, steps_);
    layout::Report("Slice", *view, "shared storage");
    return {view};
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceForward"}, input, starts_, ends_, steps_)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
  if (layout::LegacyViews()) ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  if (!layout::LegacyViews()) {
    auto grad = std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                         grad_output->GetDevice());
    if (grad->NumElements()) grad->Fill(0.f);
    layout::Slice(*grad, starts_, ends_, steps_)->CopyFrom(*grad_output);
    return {grad};
  }
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
