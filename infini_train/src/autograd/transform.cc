#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

std::shared_ptr<Tensor> ZeroCopyTranspose(const std::shared_ptr<Tensor> &input,
                                          int64_t dim0, int64_t dim1) {
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  if (dim0 < 0) {
    dim0 += ndim;
  }
  if (dim1 < 0) {
    dim1 += ndim;
  }
  CHECK_GE(dim0, 0) << "Transpose dim0 out of range: " << dim0;
  CHECK_LT(dim0, ndim) << "Transpose dim0 out of range: " << dim0;
  CHECK_GE(dim1, 0) << "Transpose dim1 out of range: " << dim1;
  CHECK_LT(dim1, ndim) << "Transpose dim1 out of range: " << dim1;

  auto new_dims = input->Dims();
  auto new_strides = input->Strides();
  std::swap(new_dims[dim0], new_dims[dim1]);
  std::swap(new_strides[dim0], new_strides[dim1]);
  return input->AsStrided(new_dims, new_strides);
}

std::vector<int64_t> NormalizePermutation(const std::vector<int64_t> &dims,
                                          int64_t ndim) {
  CHECK_EQ(static_cast<int64_t>(dims.size()), ndim)
      << "Permute dims size (" << dims.size() << ") must match tensor rank ("
      << ndim << ")";
  std::vector<int64_t> perm(static_cast<size_t>(ndim));
  std::vector<bool> seen(static_cast<size_t>(ndim), false);
  for (int64_t i = 0; i < ndim; ++i) {
    int64_t d = dims[i] < 0 ? dims[i] + ndim : dims[i];
    CHECK_GE(d, 0) << "Permute dim out of range: " << dims[i];
    CHECK_LT(d, ndim) << "Permute dim out of range: " << dims[i];
    CHECK(!seen[d]) << "Permute duplicate dim: " << d;
    seen[d] = true;
    perm[i] = d;
  }
  return perm;
}

std::shared_ptr<Tensor> ZeroCopyPermute(const std::shared_ptr<Tensor> &input,
                                        const std::vector<int64_t> &perm) {
  const auto &old_dims = input->Dims();
  const auto &old_strides = input->Strides();
  std::vector<int64_t> new_dims(perm.size());
  std::vector<int64_t> new_strides(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    new_dims[i] = old_dims[perm[i]];
    new_strides[i] = old_strides[perm[i]];
  }
  return input->AsStrided(new_dims, new_strides);
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0]->EnsureContiguous("TrilForward",
                                                  FallbackReason::kUnadaptedOp);

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto grad_output = grad_outputs[0]->EnsureContiguous(
      "TrilBackward", FallbackReason::kUnadaptedOp);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0]->EnsureContiguous("TriuForward",
                                                  FallbackReason::kUnadaptedOp);

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto grad_output = grad_outputs[0]->EnsureContiguous(
      "TriuBackward", FallbackReason::kUnadaptedOp);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    auto contig = input->EnsureContiguous("TransposeForward",
                                          FallbackReason::kForcedByEnv);
    auto device = contig->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeForward"}, contig, dim0_, dim1_)};
  }

  StrideFeedback::Instance().RecordZeroCopyHit("Transpose");
  return {ZeroCopyTranspose(input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    auto contig = grad_output->EnsureContiguous("TransposeBackward",
                                                FallbackReason::kForcedByEnv);
    auto device = contig->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeBackward"}, contig, dim0_, dim1_)};
  }

  StrideFeedback::Instance().RecordZeroCopyHit("TransposeBackward");
  return {ZeroCopyTranspose(grad_output, dim0_, dim1_)};
}

std::optional<DataType> Transpose::RequiredGradOutputDtype(int output_idx,
                                                           int depth) const {
  if (output_idx != 0 || StrideFeedback::Instance().ForceContiguousFallback()) {
    return std::nullopt;
  }
  return ConsumerGradInputDtype(0, depth + 1);
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto perm =
      NormalizePermutation(dims_, static_cast<int64_t>(input->Dims().size()));

  StrideFeedback::Instance().RecordZeroCopyHit("Permute");
  auto view = ZeroCopyPermute(input, perm);
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    return {
        view->EnsureContiguous("PermuteForward", FallbackReason::kForcedByEnv)};
  }
  return {view};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const int64_t ndim = static_cast<int64_t>(grad_output->Dims().size());
  const auto perm = NormalizePermutation(dims_, ndim);
  std::vector<int64_t> inv_perm(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    inv_perm[perm[i]] = static_cast<int64_t>(i);
  }

  StrideFeedback::Instance().RecordZeroCopyHit("PermuteBackward");
  auto view = ZeroCopyPermute(grad_output, inv_perm);
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    return {view->EnsureContiguous("PermuteBackward",
                                   FallbackReason::kForcedByEnv)};
  }
  return {view};
}

std::optional<DataType> Permute::RequiredGradOutputDtype(int output_idx,
                                                         int depth) const {
  if (output_idx != 0 || StrideFeedback::Instance().ForceContiguousFallback()) {
    return std::nullopt;
  }
  return ConsumerGradInputDtype(0, depth + 1);
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &src_dims = input->Dims();
  CHECK_GE(target_dims_.size(), src_dims.size())
      << "Expand target rank (" << target_dims_.size()
      << ") must be >= input rank (" << src_dims.size() << ")";

  const size_t pad = target_dims_.size() - src_dims.size();
  std::vector<int64_t> resolved_dims = target_dims_;
  for (size_t i = 0; i < resolved_dims.size(); ++i) {
    if (resolved_dims[i] == -1) {
      CHECK_GE(i, pad)
          << "Expand cannot use -1 for a newly prepended leading dimension";
      resolved_dims[i] = src_dims[i - pad];
    }
    CHECK_GE(resolved_dims[i], 0)
        << "Expand target dim must be non-negative, got " << resolved_dims[i];
  }

  const auto out_strides =
      ComputeBroadcastStrides(src_dims, input->Strides(), resolved_dims);
  StrideFeedback::Instance().RecordZeroCopyHit("Expand");
  auto view = input->AsStrided(resolved_dims, out_strides);
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    return {
        view->EnsureContiguous("ExpandForward", FallbackReason::kForcedByEnv)};
  }
  return {view};
}

void Expand::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad = grad_outputs[0];

  const size_t grad_ndim = grad->Dims().size();
  const size_t in_ndim = input_dims_.size();
  CHECK_GE(grad_ndim, in_ndim);
  const size_t leading_dims = grad_ndim - in_ndim;

  bool needs_reduction = leading_dims > 0;
  if (!needs_reduction) {
    for (size_t d = 0; d < in_ndim; ++d) {
      if (input_dims_[d] == 1 && grad->Dims()[d] > 1) {
        needs_reduction = true;
        break;
      }
    }
  }
  if (!needs_reduction) {
    return {grad};
  }

  const auto device = grad->GetDevice().type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if ((device != Device::DeviceType::kCPU &&
       device != Device::DeviceType::kCUDA) ||
      force_contig) {
    grad = grad->EnsureContiguous("ExpandBackward",
                                  force_contig ? FallbackReason::kForcedByEnv
                                               : FallbackReason::kUnadaptedOp,
                                  "reduction sum requires contiguous input");
  }
  const DataType orig_dtype = grad->Dtype();
  const bool upcast_for_sum =
      (orig_dtype == DataType::kBFLOAT16 || orig_dtype == DataType::kFLOAT16);
  if (upcast_for_sum) {
    grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  }
  for (size_t i = 0; i < leading_dims; ++i) {
    grad = grad->Sum(0, /*keep_dim=*/false);
  }
  for (size_t d = 0; d < in_ndim; ++d) {
    if (input_dims_[d] == 1 && grad->Dims()[d] > 1) {
      grad = grad->Sum(static_cast<int64_t>(d), /*keep_dim=*/true);
    }
  }
  if (upcast_for_sum) {
    grad = std::make_shared<Tensor>(grad->To(orig_dtype));
  }
  return {grad};
}

std::optional<DataType> Expand::RequiredGradOutputDtype(int output_idx,
                                                        int depth) const {
  if (output_idx != 0 || input_dims_.size() != target_dims_.size()) {
    return std::nullopt;
  }
  const auto target = ConsumerGradInputDtype(0, depth + 1);
  if (target.has_value() &&
      (*target == DataType::kBFLOAT16 || *target == DataType::kFLOAT16)) {
    return target;
  }
  return std::nullopt;
}

std::optional<std::vector<int64_t>> Expand::RequiredGradOutputReducedDims(
    int output_idx, int /*depth*/) const {
  if (output_idx != 0 || input_dims_.size() != target_dims_.size()) {
    return std::nullopt;
  }
  return input_dims_;
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0];
  auto mask = mask_;

  auto device = input->GetDevice().type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if ((device != Device::DeviceType::kCPU &&
       device != Device::DeviceType::kCUDA) ||
      force_contig) {
    const auto reason = force_contig ? FallbackReason::kForcedByEnv
                                     : FallbackReason::kUnadaptedOp;
    input = input->EnsureContiguous("MaskForward", reason);
    mask = mask->EnsureContiguous("MaskForward", reason);
  } else if (!input->IsContiguous() || !mask->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("MaskForward");
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto grad_output = grad_outputs[0];
  auto mask = mask_;

  auto device = grad_output->GetDevice().type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if ((device != Device::DeviceType::kCPU &&
       device != Device::DeviceType::kCUDA) ||
      force_contig) {
    const auto reason = force_contig ? FallbackReason::kForcedByEnv
                                     : FallbackReason::kUnadaptedOp;
    grad_output = grad_output->EnsureContiguous("MaskBackward", reason);
    mask = mask->EnsureContiguous("MaskBackward", reason);
  } else if (!grad_output->IsContiguous() || !mask->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("MaskBackward");
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0]->EnsureContiguous("RepeatInterleaveForward",
                                                  FallbackReason::kUnadaptedOp);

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
  auto grad_output = grad_outputs[0]->EnsureContiguous(
      "RepeatInterleaveBackward", FallbackReason::kUnadaptedOp);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();

  if (split_sizes_.empty() && force_contig) {
    auto contig =
        input->EnsureContiguous("SplitForward", FallbackReason::kForcedByEnv);
    auto device = contig->GetDevice().type();
    return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
        {device, "SplitForward"}, contig, split_size_, dim_);
  }

  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const int64_t ndim = static_cast<int64_t>(in_dims.size());
  const int64_t dim = dim_ < 0 ? dim_ + ndim : dim_;
  CHECK_GE(dim, 0);
  CHECK_LT(dim, ndim);

  const int64_t dim_size = in_dims[dim];
  std::vector<std::shared_ptr<Tensor>> outputs;

  if (!split_sizes_.empty()) {
    int64_t total = 0;
    for (int64_t s : split_sizes_) {
      CHECK_GE(s, 0) << "Split section size must be non-negative, got " << s;
      total += s;
    }
    CHECK_EQ(total, dim_size) << "Sum of split_sizes (" << total
                              << ") must equal dim size (" << dim_size << ")";
    outputs.reserve(split_sizes_.size());
    int64_t start = 0;
    for (int64_t len : split_sizes_) {
      auto chunk_dims = in_dims;
      chunk_dims[dim] = len;
      const int64_t chunk_offset =
          input->StorageOffset() + start * in_strides[dim];
      auto view = input->AsStrided(chunk_dims, in_strides, chunk_offset);
      if (force_contig) {
        view = view->EnsureContiguous("SplitForward",
                                      FallbackReason::kForcedByEnv);
      }
      outputs.push_back(std::move(view));
      start += len;
    }
    if (!force_contig) {
      StrideFeedback::Instance().RecordZeroCopyHit("Split");
    }
    return outputs;
  }

  CHECK_GT(split_size_, 0) << "Split requires split_size > 0";
  if (dim_size == 0) {
    outputs.push_back(input->AsStrided(in_dims, in_strides));
    return outputs;
  }

  outputs.reserve(
      static_cast<size_t>((dim_size + split_size_ - 1) / split_size_));
  for (int64_t start = 0; start < dim_size; start += split_size_) {
    const int64_t len = std::min(split_size_, dim_size - start);
    auto chunk_dims = in_dims;
    chunk_dims[dim] = len;
    const int64_t chunk_offset =
        input->StorageOffset() + start * in_strides[dim];
    outputs.push_back(input->AsStrided(chunk_dims, in_strides, chunk_offset));
  }
  StrideFeedback::Instance().RecordZeroCopyHit("Split");
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool allow_reshaped, std::optional<DataType> target_dtype) {
  CHECK(!grad_outputs.empty());
  const int64_t ndim = static_cast<int64_t>(input_dims_.size());
  const int64_t dim = dim_ < 0 ? dim_ + ndim : dim_;

  std::shared_ptr<Tensor> first_valid = nullptr;
  bool all_valid_contig = grad_outputs.size() >= 2;
  int64_t check_start = 0;
  for (size_t i = 0; i < grad_outputs.size(); ++i) {
    const auto &g = grad_outputs[i];
    const int64_t len =
        !split_sizes_.empty()
            ? split_sizes_[i]
            : std::min(split_size_, input_dims_[dim] - check_start);
    check_start += len;
    if (g) {
      if (!first_valid) {
        first_valid = g;
      }
      if (!g->IsContiguous() || g->Dtype() != first_valid->Dtype() ||
          static_cast<int64_t>(g->Dims().size()) != ndim) {
        all_valid_contig = false;
      } else {
        for (int64_t d = 0; d < ndim; ++d) {
          if (g->Dims()[d] != (d == dim ? len : input_dims_[d])) {
            all_valid_contig = false;
            break;
          }
        }
      }
    } else {
      all_valid_contig = false;
    }
  }
  CHECK_NOTNULL(first_valid);

  const auto device = first_valid->GetDevice();
  DataType dtype = first_valid->Dtype();

  if (all_valid_contig &&
      Dispatcher::Instance().HasKernel({device.type(), "ConcatForward"})) {
    auto out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "ConcatForward"}, grad_outputs, dim);
    if (device.type() != Device::DeviceType::kCPU &&
        device.type() != Device::DeviceType::kCUDA) {
      core::DeviceGuard guard(device);
      auto *impl = core::GetDeviceGuardImpl(device.type());
      impl->SynchronizeStream(impl->GetStream(device));
    }
    return {std::move(out)};
  }

  // On external backends lacking CopyStrided (e.g. unmodified PrivateUse1
  // MACA), materialize each chunk on-device and run a single ConcatForward to
  // avoid host round-trips during QKV split backward.
  if (device.type() != Device::DeviceType::kCPU &&
      device.type() != Device::DeviceType::kCUDA &&
      !Dispatcher::Instance().HasKernel({device.type(), "CopyStrided"}) &&
      Dispatcher::Instance().HasKernel({device.type(), "ConcatForward"})) {
    std::vector<std::shared_ptr<Tensor>> concat_inputs;
    concat_inputs.reserve(grad_outputs.size());
    int64_t ext_start = 0;
    for (size_t i = 0; i < grad_outputs.size(); ++i) {
      const int64_t len =
          !split_sizes_.empty()
              ? split_sizes_[i]
              : std::min(split_size_, input_dims_[dim] - ext_start);
      ext_start += len;
      if (len == 0) {
        continue;
      }
      auto chunk_dims = input_dims_;
      chunk_dims[dim] = len;
      const auto &g = grad_outputs[i];
      if (g) {
        std::shared_ptr<Tensor> chunk = g;
        if (allow_reshaped && chunk->Dims() != chunk_dims) {
          chunk = chunk->Reshape(chunk_dims);
        }
        chunk = chunk->Contiguous();
        if (chunk->Dtype() != dtype) {
          chunk = std::make_shared<Tensor>(chunk->To(dtype));
        }
        concat_inputs.push_back(std::move(chunk));
      } else {
        auto zeros = std::make_shared<Tensor>(chunk_dims, dtype, device);
        zeros->Fill(0.0f);
        concat_inputs.push_back(std::move(zeros));
      }
    }
    if (concat_inputs.size() == 1) {
      return {std::move(concat_inputs[0])};
    }
    auto out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "ConcatForward"}, concat_inputs, dim);
    // Synchronize so host-stack metadata arrays inside unmodified external
    // backend ConcatForward finish their H2D copy before returning.
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
    return {std::move(out)};
  }

  if (target_dtype.has_value() && (*target_dtype == DataType::kBFLOAT16 ||
                                   *target_dtype == DataType::kFLOAT16)) {
    for (const auto &g : grad_outputs) {
      if (g && g->Dtype() == *target_dtype) {
        dtype = *target_dtype;
        break;
      }
    }
  }

  auto grad_input = std::make_shared<Tensor>(input_dims_, dtype, device);
  const auto &grad_strides = grad_input->Strides();

  std::vector<std::shared_ptr<Tensor>> copy_dsts;
  std::vector<std::shared_ptr<Tensor>> copy_srcs;
  if (device.type() == Device::DeviceType::kCUDA) {
    copy_dsts.reserve(grad_outputs.size());
    copy_srcs.reserve(grad_outputs.size());
  }

  int64_t start = 0;
  for (size_t i = 0; i < grad_outputs.size(); ++i) {
    const int64_t len = !split_sizes_.empty()
                            ? split_sizes_[i]
                            : std::min(split_size_, input_dims_[dim] - start);
    if (len == 0) {
      continue;
    }
    auto chunk_dims = input_dims_;
    chunk_dims[dim] = len;
    const int64_t chunk_offset = start * grad_strides[dim];
    const auto &g = grad_outputs[i];
    if (g) {
      std::shared_ptr<Tensor> chunk_view;
      if (allow_reshaped && g->Dims() != chunk_dims) {
        const auto view_strides =
            ComputeViewStrides(chunk_dims, grad_strides, g->Dims());
        CHECK(view_strides.has_value())
            << "Split::BackwardForEngine received incompatible reshaped grad";
        chunk_view =
            grad_input->AsStrided(g->Dims(), *view_strides, chunk_offset);
      } else {
        chunk_view =
            grad_input->AsStrided(chunk_dims, grad_strides, chunk_offset);
      }
      auto src_g =
          (g->Dtype() == dtype) ? g : std::make_shared<Tensor>(g->To(dtype));
      if (device.type() == Device::DeviceType::kCUDA &&
          src_g->GetDevice() == device && src_g->Dtype() == dtype &&
          src_g->NumElements() > 0) {
        copy_dsts.push_back(std::move(chunk_view));
        copy_srcs.push_back(std::move(src_g));
      } else {
        chunk_view->CopyFrom(src_g);
      }
    } else {
      auto chunk_view =
          grad_input->AsStrided(chunk_dims, grad_strides, chunk_offset);
      chunk_view->Fill(0.0f);
    }
    start += len;
  }

  if (copy_dsts.size() >= 2 &&
      Dispatcher::Instance().HasKernel(
          {Device::DeviceType::kCUDA, "CopyStridedMulti"})) {
    core::DeviceGuard guard(device);
    const auto *dsts_ptr = &copy_dsts;
    const auto *srcs_ptr = &copy_srcs;
    Dispatcher::Instance().Call<void>(
        {Device::DeviceType::kCUDA, "CopyStridedMulti"}, dsts_ptr, srcs_ptr);
  } else {
    for (size_t i = 0; i < copy_dsts.size(); ++i) {
      copy_dsts[i]->CopyFrom(copy_srcs[i]);
    }
  }
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*allow_reshaped=*/false);
}

std::optional<DataType> Split::RequiredGradOutputDtype(int output_idx,
                                                       int depth) const {
  if (output_idx < 0) {
    return std::nullopt;
  }
  const auto target = ConsumerGradInputDtype(0, depth + 1);
  if (target.has_value() &&
      (*target == DataType::kBFLOAT16 || *target == DataType::kFLOAT16)) {
    return target;
  }
  return std::nullopt;
}

bool Split::AcceptsReshapedGradOutput(
    int output_idx, const std::vector<int64_t> &actual_dims) const {
  if (StrideFeedback::Instance().ForceContiguousFallback() || output_idx < 0 ||
      input_dims_.empty()) {
    return false;
  }
  const int64_t ndim = static_cast<int64_t>(input_dims_.size());
  const int64_t dim = dim_ < 0 ? dim_ + ndim : dim_;
  int64_t len = 0;
  if (!split_sizes_.empty()) {
    if (static_cast<size_t>(output_idx) >= split_sizes_.size()) {
      return false;
    }
    len = split_sizes_[static_cast<size_t>(output_idx)];
  } else {
    if (split_size_ <= 0) {
      return false;
    }
    const int64_t start = static_cast<int64_t>(output_idx) * split_size_;
    if (start >= input_dims_[dim]) {
      return false;
    }
    len = std::min(split_size_, input_dims_[dim] - start);
  }
  if (len <= 0) {
    return false;
  }
  auto chunk_dims = input_dims_;
  chunk_dims[dim] = len;
  if (ComputeNumElements(actual_dims) != ComputeNumElements(chunk_dims)) {
    return false;
  }
  const auto grad_strides = ComputeContiguousStrides(input_dims_);
  return ComputeViewStrides(chunk_dims, grad_strides, actual_dims).has_value();
}

std::vector<std::shared_ptr<Tensor>> Split::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto target_dtype = ConsumerGradInputDtype(0);
  const bool want_narrow =
      target_dtype.has_value() && (*target_dtype == DataType::kBFLOAT16 ||
                                   *target_dtype == DataType::kFLOAT16);
  if (grad_outputs.size() >= 2 && want_narrow) {
    bool all_f32_contig = true;
    for (const auto &g : grad_outputs) {
      if (!g || !g->IsContiguous() || g->Dtype() != DataType::kFLOAT32) {
        all_f32_contig = false;
        break;
      }
    }
    if (all_f32_contig) {
      const auto dev_type = grad_outputs[0]->GetDevice().type();
      auto &disp = Dispatcher::Instance();
      if (dev_type == Device::DeviceType::kCUDA &&
          disp.HasKernel({dev_type, "ConcatForwardWithDtype"})) {
        const int64_t ndim = static_cast<int64_t>(input_dims_.size());
        const int64_t dim = dim_ < 0 ? dim_ + ndim : dim_;
        const DataType out_dtype = *target_dtype;
        return {disp.Call<std::shared_ptr<Tensor>>(
            {dev_type, "ConcatForwardWithDtype"}, grad_outputs, dim,
            out_dtype)};
      }
    }
  }
  return BackwardImpl(grad_outputs, /*allow_reshaped=*/true,
                      want_narrow ? target_dtype : std::nullopt);
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  bool any_non_contig = false;
  for (const auto &t : input_tensors) {
    if (!t->IsContiguous()) {
      any_non_contig = true;
      break;
    }
  }
  const auto dev = input_tensors[0]->GetDevice();
  const auto device = dev.type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if (any_non_contig && !force_contig &&
      (device == Device::DeviceType::kCPU ||
       device == Device::DeviceType::kCUDA)) {
    const auto &in_dims = input_tensors[0]->Dims();
    const auto dtype = input_tensors[0]->Dtype();
    const int64_t out_ndim = static_cast<int64_t>(in_dims.size()) + 1;
    const int64_t dim = dim_ < 0 ? dim_ + out_ndim : dim_;
    CHECK_GE(dim, 0);
    CHECK_LT(dim, out_ndim);
    for (const auto &t : input_tensors) {
      CHECK(t->Dims() == in_dims) << "StackForward shape mismatch";
      CHECK(t->Dtype() == dtype) << "StackForward dtype mismatch";
      CHECK(t->GetDevice() == dev) << "StackForward device mismatch";
    }
    std::vector<int64_t> out_dims = in_dims;
    out_dims.insert(out_dims.begin() + dim,
                    static_cast<int64_t>(input_tensors.size()));
    auto output = std::make_shared<Tensor>(out_dims, dtype, dev);
    const auto &out_strides = output->Strides();
    std::vector<int64_t> slice_strides;
    slice_strides.reserve(in_dims.size());
    for (int64_t d = 0; d < out_ndim; ++d) {
      if (d != dim) {
        slice_strides.push_back(out_strides[d]);
      }
    }
    for (size_t i = 0; i < input_tensors.size(); ++i) {
      const int64_t offset = static_cast<int64_t>(i) * out_strides[dim];
      auto slice_view = output->AsStrided(in_dims, slice_strides, offset);
      slice_view->CopyFrom(input_tensors[i]);
    }
    StrideFeedback::Instance().RecordZeroCopyHit("StackForward");
    return {output};
  }

  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  const auto reason = force_contig ? FallbackReason::kForcedByEnv
                                   : FallbackReason::kUnadaptedOp;
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(t->EnsureContiguous("StackForward", reason));
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, contig_inputs, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  if (!StrideFeedback::Instance().ForceContiguousFallback()) {
    const int64_t out_ndim = static_cast<int64_t>(grad_output->Dims().size());
    const int64_t dim = dim_ < 0 ? dim_ + out_ndim : dim_;
    CHECK_GE(dim, 0);
    CHECK_LT(dim, out_ndim);
    const int64_t num_inputs = grad_output->Dims()[dim];
    const auto &out_dims = grad_output->Dims();
    const auto &out_strides = grad_output->Strides();

    std::vector<int64_t> slice_dims;
    std::vector<int64_t> slice_strides;
    slice_dims.reserve(static_cast<size_t>(out_ndim - 1));
    slice_strides.reserve(static_cast<size_t>(out_ndim - 1));
    for (int64_t d = 0; d < out_ndim; ++d) {
      if (d != dim) {
        slice_dims.push_back(out_dims[d]);
        slice_strides.push_back(out_strides[d]);
      }
    }

    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(static_cast<size_t>(num_inputs));
    for (int64_t i = 0; i < num_inputs; ++i) {
      const int64_t offset =
          grad_output->StorageOffset() + i * out_strides[dim];
      grads.push_back(
          grad_output->AsStrided(slice_dims, slice_strides, offset));
    }
    StrideFeedback::Instance().RecordZeroCopyHit("StackBackward");
    return grads;
  }

  auto contig = grad_output->EnsureContiguous("StackBackward",
                                              FallbackReason::kForcedByEnv);

  auto device = contig->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, contig)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  bool any_non_contig = false;
  for (const auto &t : input_tensors) {
    if (!t->IsContiguous()) {
      any_non_contig = true;
      break;
    }
  }
  const auto dev = input_tensors[0]->GetDevice();
  const auto device = dev.type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if (any_non_contig && !force_contig &&
      (device == Device::DeviceType::kCPU ||
       device == Device::DeviceType::kCUDA)) {
    const auto &first_dims = input_tensors[0]->Dims();
    const auto dtype = input_tensors[0]->Dtype();
    const int64_t ndim = static_cast<int64_t>(first_dims.size());
    const int64_t dim = dim_ < 0 ? dim_ + ndim : dim_;
    CHECK_GE(dim, 0);
    CHECK_LT(dim, ndim);
    std::vector<int64_t> out_dims = first_dims;
    out_dims[dim] = 0;
    for (const auto &t : input_tensors) {
      CHECK_EQ(static_cast<int64_t>(t->Dims().size()), ndim)
          << "ConcatForward rank mismatch";
      CHECK(t->Dtype() == dtype) << "ConcatForward dtype mismatch";
      CHECK(t->GetDevice() == dev) << "ConcatForward device mismatch";
      for (int64_t d = 0; d < ndim; ++d) {
        if (d != dim) {
          CHECK_EQ(t->Dims()[d], first_dims[d])
              << "ConcatForward non-concat dim mismatch";
        }
      }
      out_dims[dim] += t->Dims()[dim];
    }
    auto output = std::make_shared<Tensor>(out_dims, dtype, dev);
    const auto &out_strides = output->Strides();
    int64_t start = 0;
    for (const auto &t : input_tensors) {
      const int64_t offset = start * out_strides[dim];
      auto slice_view = output->AsStrided(t->Dims(), out_strides, offset);
      slice_view->CopyFrom(t);
      start += t->Dims()[dim];
    }
    StrideFeedback::Instance().RecordZeroCopyHit("ConcatForward");
    return {output};
  }

  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  const auto reason = force_contig ? FallbackReason::kForcedByEnv
                                   : FallbackReason::kUnadaptedOp;
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(t->EnsureContiguous("ConcatForward", reason));
  }
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(contig_inputs, dim_)};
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
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  if (!StrideFeedback::Instance().ForceContiguousFallback()) {
    const int64_t out_ndim = static_cast<int64_t>(grad_output->Dims().size());
    const int64_t dim = dim_ < 0 ? dim_ + out_ndim : dim_;
    CHECK_GE(dim, 0);
    CHECK_LT(dim, out_ndim);
    const auto &out_strides = grad_output->Strides();

    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(input_dims_list_.size());
    int64_t start = 0;
    for (const auto &in_dims : input_dims_list_) {
      const int64_t offset =
          grad_output->StorageOffset() + start * out_strides[dim];
      grads.push_back(grad_output->AsStrided(in_dims, out_strides, offset));
      start += in_dims[dim];
    }
    StrideFeedback::Instance().RecordZeroCopyHit("ConcatBackward");
    return grads;
  }

  auto contig = grad_output->EnsureContiguous("ConcatBackward",
                                              FallbackReason::kForcedByEnv);

  auto device = contig->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      contig, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    auto contig =
        input->EnsureContiguous("SliceForward", FallbackReason::kForcedByEnv);
    auto device = contig->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SliceForward"}, contig, starts_, ends_, steps_)};
  }

  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const size_t ndim = in_dims.size();
  CHECK_EQ(starts_.size(), ndim);
  CHECK_EQ(ends_.size(), ndim);
  CHECK_EQ(steps_.size(), ndim);

  std::vector<int64_t> out_dims(ndim);
  std::vector<int64_t> out_strides(ndim);
  int64_t out_offset = input->StorageOffset();

  for (size_t d = 0; d < ndim; ++d) {
    CHECK_GT(steps_[d], 0) << "Slice step must be positive at dim " << d;
    CHECK_GE(starts_[d], 0) << "Slice start must be non-negative at dim " << d;
    CHECK_LE(starts_[d], ends_[d])
        << "Slice start (" << starts_[d] << ") > end (" << ends_[d]
        << ") at dim " << d;
    CHECK_LE(ends_[d], in_dims[d])
        << "Slice end (" << ends_[d] << ") > dim size (" << in_dims[d]
        << ") at dim " << d;

    out_dims[d] = (ends_[d] > starts_[d])
                      ? ((ends_[d] - starts_[d] + steps_[d] - 1) / steps_[d])
                      : 0;
    out_strides[d] = in_strides[d] * steps_[d];
    out_offset += starts_[d] * in_strides[d];
  }

  StrideFeedback::Instance().RecordZeroCopyHit("Slice");
  return {input->AsStrided(out_dims, out_strides, out_offset)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // Only input_dims_ is needed for backward; do not save the full input tensor.
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const size_t ndim = input_dims_.size();
  bool is_full_slice = true;
  for (size_t d = 0; d < ndim; ++d) {
    if (starts_[d] != 0 || ends_[d] != input_dims_[d] || steps_[d] != 1) {
      is_full_slice = false;
      break;
    }
  }
  if (is_full_slice) {
    StrideFeedback::Instance().RecordZeroCopyHit("SliceBackward");
    return {grad_output};
  }

  auto grad_input = std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                             grad_output->GetDevice());

  if (grad_output->NumElements() == 0) {
    grad_input->Fill(0.0f);
    return {grad_input};
  }

  const auto dev_type = grad_output->GetDevice().type();
  if (dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA &&
      !Dispatcher::Instance().HasKernel({dev_type, "CopyStrided"}) &&
      Dispatcher::Instance().HasKernel({dev_type, "SliceBackward"})) {
    // Reuse grad_input as the shape carrier because backend SliceBackward only
    // inspects input->Dims() and allocates/zero-fills its own output.
    auto contig_grad = grad_output->Contiguous();
    auto out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev_type, "SliceBackward"}, contig_grad, grad_input, starts_, ends_,
        steps_);
    core::DeviceGuard guard(grad_output->GetDevice());
    auto *impl = core::GetDeviceGuardImpl(dev_type);
    impl->SynchronizeStream(impl->GetStream(grad_output->GetDevice()));
    return {std::move(out)};
  }

  grad_input->Fill(0.0f);

  const auto &grad_in_strides = grad_input->Strides();
  std::vector<int64_t> slice_strides(ndim);
  int64_t slice_offset = 0;
  for (size_t d = 0; d < ndim; ++d) {
    slice_strides[d] = grad_in_strides[d] * steps_[d];
    slice_offset += starts_[d] * grad_in_strides[d];
  }

  auto grad_slice_view =
      grad_input->AsStrided(grad_output->Dims(), slice_strides, slice_offset);
  grad_slice_view->CopyFrom(grad_output);
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &x = input_tensors[0];
  const auto &freqs_cis = input_tensors[1];
  CHECK(!freqs_cis->requires_grad())
      << "Fused RotaryEmbedding does not support gradients for freqs_cis";

  if (!x->IsContiguous() || !freqs_cis->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("RotaryEmbeddingForward");
  }

  const auto device = x->GetDevice().type();
  if (requested_out_dtype_.has_value() || transpose_th_) {
    const DataType out_dtype = requested_out_dtype_.value_or(
        PromoteDataTypes(x->Dtype(), freqs_cis->Dtype()));
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "RotaryEmbeddingForwardWithOptions"}, x, freqs_cis,
        rotary_interleaved_, out_dtype, transpose_th_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RotaryEmbeddingForward"}, x, freqs_cis, rotary_interleaved_)};
}

void RotaryEmbedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &x = input_tensors[0];
  const auto &freqs_cis = input_tensors[1];
  input_dims_ = x->Dims();
  input_dtype_ = x->Dtype();
  promoted_dtype_ = PromoteDataTypes(x->Dtype(), freqs_cis->Dtype());
  ctx_.SaveForBackward({freqs_cis});
}

std::optional<DataType> RotaryEmbedding::RequiredGradOutputDtype(
    int output_idx, int depth) const {
  if (output_idx != 0 || (input_dtype_ != DataType::kBFLOAT16 &&
                          input_dtype_ != DataType::kFLOAT16)) {
    return std::nullopt;
  }
  const auto target = ConsumerGradInputDtype(0, depth + 1);
  if (target == input_dtype_) {
    return target;
  }
  return std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  std::shared_ptr<Tensor> grad_output = grad_outputs[0];
  const auto &freqs_cis = saved_tensors[0];

  if (transpose_th_) {
    auto d = grad_output->Dims();
    auto s = grad_output->Strides();
    CHECK_EQ(d.size(), 4);
    std::swap(d[1], d[2]);
    std::swap(s[1], s[2]);
    grad_output = std::make_shared<Tensor>(grad_output->GetStorage(),
                                           grad_output->StorageOffset(), d, s,
                                           grad_output->Dtype());
    if (StrideFeedback::Instance().ForceContiguousFallback()) {
      grad_output = grad_output->EnsureContiguous("RotaryEmbeddingBackward",
                                                  FallbackReason::kForcedByEnv);
    }
  }

  if (!grad_output->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("RotaryEmbeddingBackward");
  }

  DataType grad_dtype = PromoteDataTypes(grad_output->Dtype(), promoted_dtype_);
  const auto device = grad_output->GetDevice().type();
  if (use_engine_hints && device == Device::DeviceType::kCUDA &&
      grad_dtype == DataType::kFLOAT32) {
    if (const auto target = ConsumerGradInputDtype(0);
        target.has_value() && *target == input_dtype_ &&
        (*target == DataType::kBFLOAT16 || *target == DataType::kFLOAT16)) {
      grad_dtype = *target;
    }
  }
  auto grad_x = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RotaryEmbeddingBackward"}, grad_output, freqs_cis,
      rotary_interleaved_, grad_dtype);
  return {grad_x, nullptr};
}

std::vector<std::shared_ptr<Tensor>> RMSNormRotaryEmbedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  auto x = input_tensors[0];
  auto weight = input_tensors[1];
  auto freqs_cis = input_tensors[2];
  CHECK(!freqs_cis->requires_grad()) << "Fused RMSNormRotaryEmbedding does not "
                                        "support gradients for freqs_cis";

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    x = x->EnsureContiguous("RMSNormRotaryEmbeddingForward",
                            FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("RMSNormRotaryEmbeddingForward",
                                      FallbackReason::kForcedByEnv);
    freqs_cis = freqs_cis->EnsureContiguous("RMSNormRotaryEmbeddingForward",
                                            FallbackReason::kForcedByEnv);
  } else if (!x->IsContiguous() || !weight->IsContiguous() ||
             !freqs_cis->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit(
        "RMSNormRotaryEmbeddingForward");
  }

  const DataType promoted = PromoteDataTypes(
      x->Dtype(), PromoteDataTypes(weight->Dtype(), freqs_cis->Dtype()));
  const DataType out_dtype = requested_out_dtype_.value_or(promoted);
  const auto device = x->GetDevice().type();
  auto [out, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "RMSNormRotaryEmbeddingForward"}, x, weight, freqs_cis,
              eps_, rotary_interleaved_, out_dtype, transpose_th_);
  return {out, rstd};
}

void RMSNormRotaryEmbedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  const auto &x = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &freqs_cis = input_tensors[2];
  const auto &rstd = output_tensors[1];
  input_dtype_ = x->Dtype();
  promoted_dtype_ = PromoteDataTypes(
      x->Dtype(), PromoteDataTypes(weight->Dtype(), freqs_cis->Dtype()));
  ctx_.MarkNonDifferentiable({rstd});
  ctx_.SaveForBackward({x, weight, freqs_cis, rstd});
}

std::optional<DataType> RMSNormRotaryEmbedding::RequiredGradOutputDtype(
    int output_idx, int depth) const {
  if (output_idx != 0 || (input_dtype_ != DataType::kBFLOAT16 &&
                          input_dtype_ != DataType::kFLOAT16)) {
    return std::nullopt;
  }
  const auto target = ConsumerGradInputDtype(0, depth + 1);
  if (target == input_dtype_) {
    return target;
  }
  return std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> RMSNormRotaryEmbedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::vector<std::shared_ptr<Tensor>> RMSNormRotaryEmbedding::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}

std::vector<std::shared_ptr<Tensor>> RMSNormRotaryEmbedding::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
  CHECK_GE(grad_outputs.size(), 1);
  if (!grad_outputs[0]) {
    return {nullptr, nullptr, nullptr};
  }
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 4);
  auto x = saved_tensors[0];
  auto weight = saved_tensors[1];
  auto freqs_cis = saved_tensors[2];
  auto rstd = saved_tensors[3];
  auto grad_output = grad_outputs[0];

  if (transpose_th_) {
    auto d = grad_output->Dims();
    auto s = grad_output->Strides();
    CHECK_EQ(d.size(), 4);
    std::swap(d[1], d[2]);
    std::swap(s[1], s[2]);
    grad_output = std::make_shared<Tensor>(grad_output->GetStorage(),
                                           grad_output->StorageOffset(), d, s,
                                           grad_output->Dtype());
  }

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    grad_output = grad_output->EnsureContiguous(
        "RMSNormRotaryEmbeddingBackward", FallbackReason::kForcedByEnv);
    x = x->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                            FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                                      FallbackReason::kForcedByEnv);
    freqs_cis = freqs_cis->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                                            FallbackReason::kForcedByEnv);
    rstd = rstd->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                                  FallbackReason::kForcedByEnv);
  } else if (!grad_output->IsContiguous() || !x->IsContiguous() ||
             !weight->IsContiguous() || !freqs_cis->IsContiguous() ||
             !rstd->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit(
        "RMSNormRotaryEmbeddingBackward");
  }

  const DataType grad_dtype =
      PromoteDataTypes(grad_output->Dtype(), promoted_dtype_);
  const auto device = grad_output->GetDevice().type();
  DataType grad_x_dtype = grad_dtype;
  if (use_engine_hints && device == Device::DeviceType::kCUDA &&
      grad_dtype == DataType::kFLOAT32) {
    if (const auto target = ConsumerGradInputDtype(0);
        target.has_value() && *target == input_dtype_ &&
        (*target == DataType::kBFLOAT16 || *target == DataType::kFLOAT16)) {
      grad_x_dtype = *target;
    }
  }
  auto &disp = Dispatcher::Instance();
  if (grad_x_dtype != grad_dtype &&
      disp.HasKernel({device, "RMSNormRotaryEmbeddingBackwardWithDtype"})) {
    auto [grad_x, grad_weight] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {device, "RMSNormRotaryEmbeddingBackwardWithDtype"}, grad_output, x,
            weight, freqs_cis, rstd, rotary_interleaved_, grad_x_dtype,
            grad_dtype);
    return {grad_x, grad_weight, nullptr};
  }
  auto [grad_x, grad_weight] =
      disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          {device, "RMSNormRotaryEmbeddingBackward"}, grad_output, x, weight,
          freqs_cis, rstd, rotary_interleaved_, grad_dtype);
  return {grad_x, grad_weight, nullptr};
}

}  // namespace infini_train::autograd
