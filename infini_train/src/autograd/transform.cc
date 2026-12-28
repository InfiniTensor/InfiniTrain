#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/view_ops.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
namespace {

bool IsLeadingMaskShape(const std::vector<int64_t> &input_dims,
                        const std::vector<int64_t> &mask_dims) {
  if (mask_dims.empty() || mask_dims.size() > input_dims.size()) {
    return false;
  }
  for (size_t d = 0; d < mask_dims.size(); ++d) {
    if (mask_dims[d] != input_dims[d] && mask_dims[d] != 1) {
      return false;
    }
  }
  return true;
}

bool IsExactLeadingPrefix(const std::vector<int64_t> &input_dims,
                          const std::vector<int64_t> &mask_dims) {
  if (mask_dims.empty() || mask_dims.size() > input_dims.size()) {
    return false;
  }
  for (size_t d = 0; d < mask_dims.size(); ++d) {
    if (mask_dims[d] != input_dims[d]) {
      return false;
    }
  }
  return true;
}

bool IsExactTrailingSuffix(const std::vector<int64_t> &input_dims,
                           const std::vector<int64_t> &mask_dims) {
  if (mask_dims.size() > input_dims.size()) {
    return false;
  }
  size_t first_non_one = 0;
  while (first_non_one < mask_dims.size() && mask_dims[first_non_one] == 1) {
    ++first_non_one;
  }
  const size_t suffix_len = mask_dims.size() - first_non_one;
  for (size_t i = 0; i < suffix_len; ++i) {
    if (mask_dims[first_non_one + i] !=
        input_dims[input_dims.size() - suffix_len + i]) {
      return false;
    }
  }
  return true;
}

// Normalizes `mask` so unchanged flat-modulo/leading backends evaluate the
// exact logical broadcast without % 0 or alternating-stride corruption.
// Returns nullptr when `target` is empty (after validating shape/dtype).
std::shared_ptr<Tensor> PrepareMaskForBackend(
    const std::shared_ptr<Tensor> &target, const std::shared_ptr<Tensor> &mask,
    const char *op) {
  CHECK_NOTNULL(target);
  CHECK_NOTNULL(mask);
  CHECK(target->GetDevice() == mask->GetDevice())
      << op << ": input and mask must be on the same device";
  if (target->GetDevice().IsCPU()) {
    CHECK(target->Dtype() == DataType::kFLOAT32 &&
          mask->Dtype() == DataType::kFLOAT32)
        << op << ": CPU kernel supports FLOAT32 only";
  }
  const auto &in_dims = target->Dims();
  const auto &mk_dims = mask->Dims();
  const bool is_tail = layout::IsOneWayBroadcastable(in_dims, mk_dims);
  const bool is_lead = !is_tail && IsLeadingMaskShape(in_dims, mk_dims);
  CHECK(is_tail || is_lead)
      << op << ": mask shape is not broadcastable to input shape";
  if (target->NumElements() == 0) {
    return nullptr;
  }
  CHECK_GT(mask->NumElements(), 0)
      << op << ": empty mask cannot broadcast to non-empty tensor";
  if (is_tail) {
    if (IsExactTrailingSuffix(in_dims, mk_dims)) {
      return mask;
    }
    NoGradGuard no_grad;
    return layout::MaterializeContiguous(mask->Expand(in_dims),
                                         LayoutEvent::kGateMaterialize, op, 1);
  }
  if (!target->GetDevice().IsCPU() && IsExactLeadingPrefix(in_dims, mk_dims)) {
    return mask;
  }
  NoGradGuard no_grad;
  auto padded_dims = mk_dims;
  auto padded_strides = mask->Strides();
  padded_dims.resize(in_dims.size(), 1);
  padded_strides.resize(in_dims.size(), 0);
  auto aligned = mask->AsStridedInternal(padded_dims, padded_strides,
                                         mask->StorageOffset());
  return layout::MaterializeContiguous(aligned->Expand(in_dims),
                                       LayoutEvent::kGateMaterialize, op, 1);
}

}  // namespace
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

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeForward"}, input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto prepared_mask = PrepareMaskForBackend(input, mask_, "MaskForward");
  if (!prepared_mask) {
    return {std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                     input->GetDevice())};
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, prepared_mask, value_)};
}

void Mask::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                        const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({mask_});
  mask_.reset();
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  auto prepared_mask =
      PrepareMaskForBackend(grad_output, saved[0], "MaskBackward");
  if (!prepared_mask) {
    return {std::make_shared<Tensor>(grad_output->Dims(), grad_output->Dtype(),
                                     grad_output->GetDevice())};
  }
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, prepared_mask)};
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
  const auto [device, dtype] = FirstGradientOptions(grad_outputs);
  if (layout::NumElements(input_dims_) == 0) {
    return {std::make_shared<Tensor>(input_dims_, dtype, device)};
  }
  auto parts = grad_outputs;
  int64_t remaining = input_dims_.at(dim_);
  auto dims = input_dims_;
  for (auto &part : parts) {
    CHECK_GT(remaining, 0);
    dims[dim_] = std::min(split_size_, remaining);
    remaining -= dims[dim_];
    if (!part) {
      part = std::make_shared<Tensor>(dims, dtype, device);
      if (part->NumElements() != 0) {
        part->Fill(0.0f);
      }
    } else {
      CHECK(part->GetDevice() == device && part->Dims() == dims);
      if (part->Dtype() != dtype) {
        part = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device.type(), "Cast"}, part, dtype);
      }
    }
  }
  CHECK_EQ(remaining, 0);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_, parts)};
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

  auto device = input->GetDevice().type();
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

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
