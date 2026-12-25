#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
Tensors LayoutCopy::Forward(const Tensors &inputs) {
  StrideFeedback::Record("Contiguous", *inputs[0], true,
                         "explicit contiguous copy");
  return {TensorLayout::Materialize(*inputs[0])};
}
Tensors LayoutCopy::Backward(const Tensors &grads) { return grads; }

Tensors Permute::Forward(const Tensors &inputs) {
  return {TensorLayout::Permute(*inputs[0], order_)};
}
Tensors Permute::Backward(const Tensors &grads) {
  std::vector<int64_t> inverse(order_.size());
  for (size_t i = 0; i < order_.size(); ++i)
    inverse[TensorLayout::Axis(order_[i], order_.size())] = i;
  return {TensorLayout::Permute(*grads[0], inverse)};
}
Tensors Expand::Forward(const Tensors &inputs) {
  input_dims_ = inputs[0]->Dims();
  return {TensorLayout::Expand(*inputs[0], dims_)};
}
Tensors Expand::Backward(const Tensors &grads) {
  auto grad = grads[0];
  if (!grad->NumElements()) {
    auto zero =
        std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
    zero->Fill(0.f);
    return {zero};
  }
  int pad = dims_.size() - input_dims_.size();
  for (int i = static_cast<int>(dims_.size()) - 1; i >= 0; --i) {
    if (i < pad || (input_dims_[i - pad] == 1 && grad->Dims()[i] != 1))
      grad = grad->Sum(i, true);
  }
  return {TensorLayout::View(*grad, input_dims_)};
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

  return {TensorLayout::Transpose(*input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  return {TensorLayout::Transpose(*grad_output, dim0_, dim1_)};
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

Tensors Split::Forward(const Tensors &inputs) {
  auto input = inputs.at(0);
  CHECK_GT(split_size_, 0);
  auto dim = TensorLayout::Axis(dim_, input->Dims().size());
  auto n = input->Dims()[dim];
  Tensors result;
  int64_t start = 0;
  do {
    auto length = std::min(split_size_, n - start);
    result.push_back(input->Narrow(dim, start, length));
    start += length;
  } while (start < n);
  return result;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

Tensors Split::Backward(const Tensors &grads) {
  auto first = std::find_if(grads.begin(), grads.end(),
                            [](const auto &g) { return g != nullptr; });
  CHECK(first != grads.end());
  auto out = std::make_shared<Tensor>(input_dims_, (*first)->Dtype(),
                                      (*first)->GetDevice());
  auto dim = TensorLayout::Axis(dim_, input_dims_.size());
  int64_t start = 0;
  for (const auto &g : grads) {
    auto length = std::min(split_size_, input_dims_[dim] - start);
    auto part = out->Narrow(dim, start, length);
    if (g)
      part->CopyFrom(*g);
    else
      part->Fill(0.f);
    start += length;
  }
  return {out};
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

Tensors Slice::Forward(const Tensors &inputs) {
  return {TensorLayout::Slice(*inputs.at(0), starts_, ends_, steps_)};
}

void Slice::SetupContext(const Tensors &inputs, const Tensors &) {
  input_dims_ = inputs[0]->Dims();
}

Tensors Slice::Backward(const Tensors &grads) {
  const auto &grad = grads[0];
  auto out =
      std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
  out->Fill(0.f);
  TensorLayout::Slice(*out, starts_, ends_, steps_)->CopyFrom(*grad);
  return {out};
}

}  // namespace infini_train::autograd
