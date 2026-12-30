#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <limits>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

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

std::shared_ptr<Tensor> Transpose::TryView(const Tensor &input) const {
  auto dims = input.Dims();
  auto strides = input.Strides();
  const int64_t rank = dims.size();
  const int64_t dim0 = dim0_ < 0 ? dim0_ + rank : dim0_;
  const int64_t dim1 = dim1_ < 0 ? dim1_ + rank : dim1_;
  CHECK_GE(dim0, 0);
  CHECK_LT(dim0, rank);
  CHECK_GE(dim1, 0);
  CHECK_LT(dim1, rank);
  std::swap(dims[dim0], dims[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return input.AliasView(dims, strides, 0);
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  const bool has_contiguous =
      Dispatcher::Instance().HasKernel({device, "ContiguousForward"});
  auto &feedback = utils::StrideFeedback::Instance();
  if (has_contiguous && !feedback.ShouldUseLegacyViewOp(kType, device)) {
    return {TryView(*input)};
  }
  feedback.Record(kType, "forward", device,
                  utils::StrideSupportStatus::kLegacyOpFallback,
                  has_contiguous ? feedback.FallbackReason(kType)
                                 : "backend_missing_contiguous",
                  input->Dims(), input->Strides(), input->StorageOffset());
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeForward"}, input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  const bool has_contiguous =
      Dispatcher::Instance().HasKernel({device, "ContiguousForward"});
  auto &feedback = utils::StrideFeedback::Instance();
  if (has_contiguous && !feedback.ShouldUseLegacyViewOp(kType, device)) {
    return {TryView(*grad_output)};
  }
  feedback.Record(kType, "backward", device,
                  utils::StrideSupportStatus::kLegacyOpFallback,
                  has_contiguous ? feedback.FallbackReason(kType)
                                 : "backend_missing_contiguous",
                  grad_output->Dims(), grad_output->Strides(),
                  grad_output->StorageOffset());
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
}

std::shared_ptr<Tensor> Permute::ApplyPermutation(
    const Tensor &input, const std::vector<int64_t> &order) const {
  std::vector<int64_t> sizes(order.size());
  std::vector<int64_t> strides(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    sizes[i] = input.Dims()[order[i]];
    strides[i] = input.Strides()[order[i]];
  }
  return input.AliasView(sizes, strides, 0);
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CHECK(Dispatcher::Instance().HasKernel(
      {input->GetDevice().type(), "ContiguousForward"}))
      << "Permute requires strided tensor support";
  const auto rank = static_cast<int64_t>(input->Dims().size());
  CHECK_EQ(dims_.size(), rank);
  inverse_.assign(rank, -1);
  auto order = dims_;
  for (int64_t i = 0; i < rank; ++i) {
    if (order[i] < 0) {
      order[i] += rank;
    }
    CHECK_GE(order[i], 0);
    CHECK_LT(order[i], rank);
    CHECK_EQ(inverse_[order[i]], -1) << "Permutation contains duplicate axes";
    inverse_[order[i]] = i;
  }
  return {ApplyPermutation(*input, order)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {ApplyPermutation(*grad_outputs[0], inverse_)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK(Dispatcher::Instance().HasKernel(
      {input->GetDevice().type(), "ContiguousForward"}))
      << "Expand requires strided tensor support";
  input_dims_ = input->Dims();
  reduce_dims_.clear();
  CHECK_GE(dims_.size(), input_dims_.size());
  const size_t leading = dims_.size() - input_dims_.size();
  auto output_dims = dims_;
  std::vector<int64_t> strides(dims_.size(), 0);
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (i < leading) {
      CHECK_GE(dims_[i], 0);
      reduce_dims_.push_back(i);
      continue;
    }
    const size_t input_dim = i - leading;
    const auto input_size = input_dims_[input_dim];
    if (dims_[i] == -1) {
      output_dims[i] = input_size;
    }
    CHECK_GE(output_dims[i], 0);
    if (output_dims[i] == input_size) {
      strides[i] = input->Strides()[input_dim];
    } else {
      CHECK_EQ(input_size, 1) << "Can only expand singleton dimensions";
      reduce_dims_.push_back(i);
    }
  }
  return {input->AliasView(output_dims, strides, 0)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto grad = grad_outputs[0];
  if (grad->NumElements() == 0) {
    auto result =
        std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
    if (result->NumElements() != 0) {
      result->Fill(0.0f);
    }
    return {result};
  }
  const auto dtype = grad->Dtype();
  for (const auto dim : reduce_dims_) {
    grad = grad->Sum(dim, /*keep_dim=*/true);
  }
  // CPU Sum accumulates in FP32. Round only after reducing every axis.
  if (grad->Dtype() != dtype) {
    grad = std::make_shared<Tensor>(grad->To(dtype));
  }
  return {grad->View(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> MakeContiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ContiguousForward"}, input)};
}

std::vector<std::shared_ptr<Tensor>> MakeContiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  std::shared_ptr<Tensor> mask = mask_;
  if (!mask->IsContiguous()) {
    utils::StrideFeedback::Instance().Record(
        kType, "forward", device,
        utils::StrideSupportStatus::kMaterializedFallback,
        "mask_requires_contiguous", mask->Dims(), mask->Strides(),
        mask->StorageOffset());
    mask = mask->Detach()->Contiguous();
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  std::shared_ptr<Tensor> mask = mask_;
  if (!mask->IsContiguous()) {
    utils::StrideFeedback::Instance().Record(
        kType, "backward", device,
        utils::StrideSupportStatus::kMaterializedFallback,
        "mask_requires_contiguous", mask->Dims(), mask->Strides(),
        mask->StorageOffset());
    mask = mask->Detach()->Contiguous();
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask)};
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

std::vector<std::shared_ptr<Tensor>> Split::QKV(
    const std::shared_ptr<Tensor> &input, int64_t query_heads,
    int64_t kv_heads) {
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_GT(kv_heads, 0);
  CHECK_GT(query_heads, 0);
  CHECK_EQ(query_heads % kv_heads, 0);
  const int64_t tail = input->Dims()[2] - query_heads;
  CHECK_EQ(tail / 2, kv_heads);
  CHECK_EQ(tail % 2, 0);

  // Keep Split's multi-output scheduling: only reachable branches need to
  // supply gradients. Other backends retain the original nested splits.
  const auto device = input->GetDevice();
  auto &feedback = utils::StrideFeedback::Instance();
  auto split = std::make_shared<Split>(query_heads, 2);
  if (query_heads != kv_heads && device.IsCUDA() &&
      feedback.AcceptsStridedForward(kType, device.type()) &&
      feedback.AcceptsStridedBackward(kType, device.type()) &&
      !feedback.ShouldUseLegacyViewOp("SplitQKVFunction", device.type()) &&
      Dispatcher::Instance().HasKernel({device.type(), "ContiguousForward"})) {
    split->kv_heads_ = kv_heads;
    feedback.Record(kType, "forward", device.type(),
                    utils::StrideSupportStatus::kDirectStrided,
                    "packed_qkv_views", input->Dims(), input->Strides(),
                    input->StorageOffset());
  }
  const auto parts = split->Apply({input});
  if (parts.size() == 3) {
    return parts;
  }
  CHECK_EQ(parts.size(), 2);
  const auto kv = parts[1]->Chunk(2, 2);
  return {parts[0], kv[0], kv[1]};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  const bool has_contiguous =
      Dispatcher::Instance().HasKernel({device, "ContiguousForward"});
  auto &feedback = utils::StrideFeedback::Instance();
  if (!has_contiguous || feedback.ShouldUseLegacyViewOp(kType, device)) {
    feedback.Record(kType, "forward", device,
                    utils::StrideSupportStatus::kLegacyOpFallback,
                    has_contiguous ? feedback.FallbackReason(kType)
                                   : "backend_missing_contiguous",
                    input->Dims(), input->Strides(), input->StorageOffset());
    return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
        {device, "SplitForward"}, input, split_size_, dim_)};
  }
  CHECK_GT(split_size_, 0);
  CHECK_GE(dim_, 0);
  CHECK_LT(dim_, input->Dims().size());
  const auto extent = input->Dims()[dim_];
  std::vector<std::shared_ptr<Tensor>> result;
  for (int64_t start = 0; start < extent;) {
    auto dims = input->Dims();
    const int64_t part = start == 0 || !kv_heads_ ? split_size_ : kv_heads_;
    dims[dim_] = std::min(part, extent - start);
    const size_t offset =
        input->NumElements() == 0
            ? 0
            : static_cast<size_t>(start) * input->Strides()[dim_];
    result.emplace_back(input->AliasView(dims, input->Strides(), offset));
    start += dims[dim_];
  }
  return result;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto first =
      std::find_if(grad_outputs.begin(), grad_outputs.end(),
                   [](const auto &grad) { return grad != nullptr; });
  CHECK(first != grad_outputs.end());
  const auto device = (*first)->GetDevice();
  // All blocks must have the same element width before concatenation.
  auto dtype = (*first)->Dtype();
  for (const auto &grad : grad_outputs) {
    if (grad && grad->Dtype() != dtype) {
      dtype = PromoteDataTypes(dtype, grad->Dtype());
    }
  }
  auto gradients = grad_outputs;
  for (size_t index = 0; index < gradients.size(); ++index) {
    if (!gradients[index]) {
      auto shape = input_dims_;
      if (kv_heads_) {
        shape[dim_] = index == 0 ? split_size_ : kv_heads_;
      } else {
        const int64_t start = static_cast<int64_t>(index) * split_size_;
        shape[dim_] = std::min(split_size_, input_dims_[dim_] - start);
      }
      gradients[index] = std::make_shared<Tensor>(shape, dtype, device);
      gradients[index]->Fill(0.0f);
    } else if (gradients[index]->Dtype() != dtype) {
      gradients[index] = std::make_shared<Tensor>(gradients[index]->To(dtype));
    }
  }
  // Stacking two equal blocks before the split axis gives the original
  // layout. CUDA can interleave them without allocating a device pointer table.
  if (device.type() == Device::DeviceType::kCUDA && gradients.size() == 2 &&
      gradients[0]->Dims() == gradients[1]->Dims() &&
      gradients[0]->IsContiguous() && gradients[1]->IsContiguous()) {
    const auto stacked = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "StackForward"}, gradients, static_cast<int64_t>(dim_));
    return {stacked->ViewStorage(input_dims_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      gradients)};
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

  const auto &input_dims = input->Dims();
  CHECK_EQ(starts_.size(), input_dims.size());
  CHECK_EQ(ends_.size(), input_dims.size());
  CHECK_EQ(steps_.size(), input_dims.size());

  auto dims = input_dims;
  auto strides = input->Strides();
  size_t element_offset = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GE(starts_[i], 0);
    CHECK_LE(starts_[i], ends_[i]);
    CHECK_LE(ends_[i], input_dims[i]);
    CHECK_GT(steps_[i], 0);
    const int64_t length = ends_[i] - starts_[i];
    dims[i] = length == 0 ? 0 : 1 + (length - 1) / steps_[i];
    if (input->NumElements() != 0) {
      element_offset += static_cast<size_t>(starts_[i]) * strides[i];
    }
    CHECK_LE(strides[i], std::numeric_limits<int64_t>::max() / steps_[i]);
    strides[i] *= steps_[i];
  }

  auto device = input->GetDevice().type();
  const bool has_contiguous =
      Dispatcher::Instance().HasKernel({device, "ContiguousForward"});
  auto &feedback = utils::StrideFeedback::Instance();
  if (has_contiguous && !feedback.ShouldUseLegacyViewOp(kType, device)) {
    return {input->AliasView(dims, strides, element_offset)};
  }
  feedback.Record(kType, "forward", device,
                  utils::StrideSupportStatus::kLegacyOpFallback,
                  has_contiguous ? feedback.FallbackReason(kType)
                                 : "backend_missing_contiguous",
                  input->Dims(), input->Strides(), input->StorageOffset());
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceForward"}, input, starts_, ends_, steps_)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // FIXME(dcj): only input's dim need to be saved
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  if (grad_output->NumElements() == 0) {
    auto gradient = std::make_shared<Tensor>(
        input->Dims(), grad_output->Dtype(), grad_output->GetDevice());
    if (gradient->NumElements() != 0) {
      gradient->Fill(0.0f);
    }
    return {gradient};
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
