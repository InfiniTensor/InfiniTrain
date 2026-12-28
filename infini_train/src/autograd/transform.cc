#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
enum class DataType : int8_t;
}

namespace infini_train::autograd {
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

  auto sizes = input->Dims();
  auto strides = input->Strides();
  if (sizes.empty()) {
    layout::NormalizeDim(dim0_, 1);
    layout::NormalizeDim(dim1_, 1);
    auto alias = input->Detach();
    layout::Report("Transpose", *alias, layout::Path::kView, "scalar");
    return {alias};
  }
  const auto a = layout::NormalizeDim(dim0_, sizes.size());
  const auto b = layout::NormalizeDim(dim1_, sizes.size());
  std::swap(sizes[a], sizes[b]);
  std::swap(strides[a], strides[b]);
  auto alias = std::make_shared<Tensor>(*input, sizes, strides, 0);
  layout::Report("Transpose", *alias, layout::Path::kView, "swapped axes");
  return {alias};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {grad_outputs.at(0)->Transpose(dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  const auto rank = input->Dims().size();
  if (order_.size() != rank) {
    throw std::invalid_argument(
        "Permute requires every dimension exactly once");
  }
  layout::Shape sizes(rank), strides(rank);
  inverse_.assign(rank, -1);
  for (size_t i = 0; i < rank; ++i) {
    const auto axis = layout::NormalizeDim(order_[i], rank);
    if (inverse_[axis] != -1) {
      throw std::invalid_argument("Permute has a duplicate dimension");
    }
    inverse_[axis] = i;
    sizes[i] = input->Dims()[axis];
    strides[i] = input->Strides()[axis];
  }
  auto alias = std::make_shared<Tensor>(*input, sizes, strides, 0);
  layout::Report("Permute", *alias, layout::Path::kView, "permuted axes");
  return {alias};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  return {grads.at(0)->Permute(inverse_)};
}

std::vector<std::shared_ptr<Tensor>> SingletonDim::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  input_dims_ = input->Dims();
  auto sizes = input_dims_;
  auto strides = input->Strides();
  if (insert_) {
    const size_t axis = layout::NormalizeDim(dim_, sizes.size() + 1);
    const int64_t pitch =
        axis == sizes.size()
            ? 1
            : layout::CheckedProduct(sizes[axis], strides[axis]);
    sizes.insert(sizes.begin() + axis, 1);
    strides.insert(strides.begin() + axis, pitch);
  } else {
    const size_t axis =
        layout::NormalizeDim(dim_, sizes.empty() ? 1 : sizes.size());
    if (!sizes.empty() && sizes[axis] == 1) {
      sizes.erase(sizes.begin() + axis);
      strides.erase(strides.begin() + axis);
    }
  }
  auto alias = std::make_shared<Tensor>(*input, sizes, strides, 0);
  layout::Report(insert_ ? "Unsqueeze" : "Squeeze", *alias, layout::Path::kView,
                 "singleton dimension");
  return {alias};
}

std::vector<std::shared_ptr<Tensor>> SingletonDim::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  return {grads.at(0)->Reshape(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  input_dims_ = input->Dims();
  if (sizes_.size() < input_dims_.size()) {
    throw std::invalid_argument("Expand cannot reduce rank");
  }
  auto sizes = sizes_;
  layout::Shape strides(sizes.size(), 0);
  const size_t pad = sizes.size() - input_dims_.size();
  for (size_t i = sizes.size(); i-- > 0;) {
    const int64_t original = i < pad ? 1 : input_dims_[i - pad];
    if (i >= pad && sizes[i] == -1) {
      sizes[i] = original;
    }
    if (sizes[i] < 0 || (original != 1 && original != sizes[i])) {
      throw std::invalid_argument(
          "Expand requires singleton or matching dimensions");
    }
    if (sizes[i] == original && !input_dims_.empty()) {
      strides[i] =
          i >= pad
              ? input->Strides()[i - pad]
              : (i + 1 == sizes.size()
                     ? 1
                     : layout::CheckedProduct(sizes[i + 1], strides[i + 1]));
    }
  }
  auto alias = std::make_shared<Tensor>(*input, sizes, strides, 0);
  layout::Report("Expand", *alias, layout::Path::kView,
                 "zero-stride broadcast");
  return {alias};
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  auto grad = grads.at(0);
  if (!grad->NumElements()) {
    auto zero =
        std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
    zero->Fill(0.0f);
    return {zero};
  }
  const size_t pad = sizes_.size() - input_dims_.size();
  for (size_t i = sizes_.size(); i-- > 0;) {
    if ((i < pad || input_dims_[i - pad] == 1) && grad->Dims()[i] != 1) {
      grad = grad->Sum(i, true);
    }
  }
  return {grad->Reshape(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  mask_ = layout::Prepare("Mask", mask_, false, "dense mask required");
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

  const int64_t extent = input->Dims().at(dim_);
  if (split_size_ > 0) {
    sections_.clear();
    int64_t start = 0;
    do {
      sections_.push_back(std::min(split_size_, extent - start));
      start += sections_.back();
    } while (start < extent);
  }
  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(sections_.size());
  int64_t start = 0;
  for (const auto length : sections_) {
    if (length < 0 || length > extent - start) {
      throw std::invalid_argument("Invalid Split section");
    }
    outputs.push_back(input->Narrow(dim_, start, length));
    start += length;
  }
  if (start != extent) {
    throw std::invalid_argument("Split sections must cover the dimension");
  }
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto first = std::find_if(grad_outputs.begin(), grad_outputs.end(),
                            [](const auto &grad) { return grad != nullptr; });
  CHECK(first != grad_outputs.end());
  const auto device = (*first)->GetDevice();
  const auto dtype = (*first)->Dtype();
  auto input_grad = std::make_shared<Tensor>(input_dims_, dtype, device);
  const bool all_present =
      std::all_of(grad_outputs.begin(), grad_outputs.end(),
                  [](const auto &grad) { return grad != nullptr; });
  if (!input_grad->NumElements()) {
    return {input_grad};
  }
  // Q/K/V have unequal lengths. A single join reads even transposed gradients
  // directly, avoiding three full-size zero fills and separate scatter passes.
  if (all_present && grad_outputs.size() == 3 &&
      !layout::UseReferenceAttention() &&
      std::all_of(grad_outputs.begin(), grad_outputs.end(),
                  [dtype](const auto &grad) {
                    return grad->Dtype() == dtype && grad->Dims().size() <= 32;
                  }) &&
      Dispatcher::Instance().HasKernel({device.type(), "JoinThree"})) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "JoinThree"}, grad_outputs[0].get(),
        grad_outputs[1].get(), grad_outputs[2].get(), input_grad.get(), dim_);
    return {input_grad};
  }
  if (!all_present) {
    input_grad->Fill(0.0f);
  }
  int64_t start = 0;
  for (size_t i = 0; i < grad_outputs.size(); ++i) {
    const auto &grad = grad_outputs[i];
    if (grad) {
      auto part = input_grad->Narrow(dim_, start, sections_.at(i));
      if (grad->Dtype() == dtype) {
        part->CopyFrom(grad);
      } else {
        part->CopyFrom(grad->To(dtype));
      }
    }
    start += sections_.at(i);
  }
  return {input_grad};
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

  auto sizes = input->Dims();
  auto strides = input->Strides();
  if (starts_.size() != sizes.size() || ends_.size() != sizes.size() ||
      steps_.size() != sizes.size()) {
    throw std::invalid_argument(
        "Slice requires one (start, end, step) per axis");
  }
  size_t offset = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (steps_[i] <= 0) {
      throw std::invalid_argument("Slice step must be positive");
    }
    auto bound = [extent = sizes[i]](int64_t value) {
      return std::clamp<int64_t>(value < 0 ? value + extent : value, 0, extent);
    };
    const auto begin = bound(starts_[i]);
    const auto end = bound(ends_[i]);
    sizes[i] = end > begin ? 1 + (end - begin - 1) / steps_[i] : 0;
    const size_t delta = layout::CheckedProduct(begin, strides[i]);
    if (delta > std::numeric_limits<size_t>::max() - offset) {
      throw std::overflow_error("Slice offset overflow");
    }
    offset += delta;
    strides[i] = layout::CheckedProduct(strides[i], steps_[i]);
  }
  auto alias = std::make_shared<Tensor>(*input, sizes, strides, offset);
  layout::Report("Slice", *alias, layout::Path::kView,
                 "adjusted origin and pitch");
  return {alias};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors.at(0)->Dims();
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs.at(0);
  auto result =
      std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
  result->Fill(0.0f);
  result->Slice(starts_, ends_, steps_)->CopyFrom(grad);
  return {result};
}

}  // namespace infini_train::autograd
