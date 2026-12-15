#include "infini_train/include/autograd/transform.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

namespace infini_train::autograd {
namespace {

int64_t NormalizeDim(int64_t dim, int64_t ndim) {
  int64_t norm = dim < 0 ? dim + ndim : dim;
  CHECK_GE(norm, 0) << "Dimension out of range: " << dim << " for ndim "
                    << ndim;
  CHECK_LT(norm, ndim) << "Dimension out of range: " << dim << " for ndim "
                       << ndim;
  return norm;
}

std::string FormatVec(const std::vector<int64_t> &v) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << v[i];
  }
  oss << "]";
  return oss.str();
}

struct SliceViewSpec {
  int64_t offset_delta = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
};

SliceViewSpec ComputeSliceSpec(const std::vector<int64_t> &in_sizes,
                               const std::vector<int64_t> &in_strides,
                               const std::vector<int64_t> &starts,
                               const std::vector<int64_t> &ends,
                               const std::vector<int64_t> &steps) {
  const size_t ndim = in_sizes.size();
  CHECK_EQ(starts.size(), ndim);
  CHECK_EQ(ends.size(), ndim);
  CHECK_EQ(steps.size(), ndim);

  SliceViewSpec spec;
  spec.sizes.resize(ndim);
  spec.strides.resize(ndim);

  for (size_t i = 0; i < ndim; ++i) {
    const int64_t dim_size = in_sizes[i];
    const int64_t step = steps[i];
    CHECK_GT(step, 0) << "Slice step must be positive, got " << step;

    int64_t s = starts[i];
    int64_t e = ends[i];
    if (s < 0) {
      s += dim_size;
    }
    if (e < 0) {
      e += dim_size;
    }
    s = std::clamp<int64_t>(s, 0, dim_size);
    e = std::clamp<int64_t>(e, 0, dim_size);
    CHECK_LE(s, e) << "Slice start (" << s << ") must be <= end (" << e
                   << ") on dim " << i;

    const int64_t len = (e > s) ? ((e - s + step - 1) / step) : 0;
    spec.sizes[i] = len;
    spec.strides[i] = in_strides[i] * step;
    if (len > 0) {
      spec.offset_delta += s * in_strides[i];
    }
  }
  return spec;
}

}  // namespace
std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = utils::EnsureLayout(
      "TrilForward", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto grad_output = utils::EnsureLayout(
      "TrilBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = utils::EnsureLayout(
      "TriuForward", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto grad_output = utils::EnsureLayout(
      "TriuBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();

  if (!utils::StrideModeGuard::IsEnabled()) {
    utils::StrideFeedback::Instance().Record(
        device, "TransposeForward", utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    auto contig = input->IsContiguous() ? input : input->Contiguous();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeForward"}, contig, dim0_, dim1_)};
  }

  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  const int64_t d0 = NormalizeDim(dim0_, ndim);
  const int64_t d1 = NormalizeDim(dim1_, ndim);

  std::vector<int64_t> new_sizes = input->Dims();
  std::vector<int64_t> new_strides = input->Strides();
  std::swap(new_sizes[static_cast<size_t>(d0)],
            new_sizes[static_cast<size_t>(d1)]);
  std::swap(new_strides[static_cast<size_t>(d0)],
            new_strides[static_cast<size_t>(d1)]);

  utils::StrideFeedback::Instance().Record(
      device, "TransposeForward", utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, input->StorageOffset(), std::move(new_sizes),
                           std::move(new_strides))};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto device = grad_output->GetDevice().type();

  if (!utils::StrideModeGuard::IsEnabled()) {
    utils::StrideFeedback::Instance().Record(
        device, "TransposeBackward", utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    auto contig =
        grad_output->IsContiguous() ? grad_output : grad_output->Contiguous();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeBackward"}, contig, dim0_, dim1_)};
  }

  const int64_t ndim = static_cast<int64_t>(grad_output->Dims().size());
  const int64_t d0 = NormalizeDim(dim0_, ndim);
  const int64_t d1 = NormalizeDim(dim1_, ndim);

  std::vector<int64_t> new_sizes = grad_output->Dims();
  std::vector<int64_t> new_strides = grad_output->Strides();
  std::swap(new_sizes[static_cast<size_t>(d0)],
            new_sizes[static_cast<size_t>(d1)]);
  std::swap(new_strides[static_cast<size_t>(d0)],
            new_strides[static_cast<size_t>(d1)]);

  utils::StrideFeedback::Instance().Record(
      device, "TransposeBackward", utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*grad_output, grad_output->StorageOffset(),
                           std::move(new_sizes), std::move(new_strides))};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = utils::EnsureLayout(
      "MaskForward", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);
  const auto mask = utils::EnsureLayout(
      "MaskForward", mask_, utils::StrideSupportLevel::kContiguousOnly);

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto grad_output = utils::EnsureLayout(
      "MaskBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);
  const auto mask = utils::EnsureLayout(
      "MaskBackward", mask_, utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = utils::EnsureLayout(
      "RepeatInterleaveForward", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);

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
  const auto grad_output = utils::EnsureLayout(
      "RepeatInterleaveBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();

  if (!utils::StrideModeGuard::IsEnabled()) {
    used_legacy_ = true;
    utils::StrideFeedback::Instance().Record(
        device, "SplitForward", utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    auto contig = input->IsContiguous() ? input : input->Contiguous();
    return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
        {device, "SplitForward"}, contig, split_size_, dim_)};
  }

  used_legacy_ = false;
  CHECK_GT(split_size_, 0) << "Split size must be positive, got "
                           << split_size_;
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  const int64_t norm_dim = NormalizeDim(dim_, static_cast<int64_t>(dims.size()));
  const int64_t dim_size = dims[static_cast<size_t>(norm_dim)];

  std::vector<std::shared_ptr<Tensor>> outputs;
  if (dim_size == 0) {
    outputs.push_back(
        Tensor::MakeView(*input, input->StorageOffset(), dims, strides));
  } else {
    for (int64_t start = 0; start < dim_size; start += split_size_) {
      const int64_t len = std::min<int64_t>(split_size_, dim_size - start);
      std::vector<int64_t> sub_sizes = dims;
      sub_sizes[static_cast<size_t>(norm_dim)] = len;
      const int64_t sub_offset =
          input->StorageOffset() + start * strides[static_cast<size_t>(norm_dim)];
      outputs.push_back(
          Tensor::MakeView(*input, sub_offset, std::move(sub_sizes), strides));
    }
  }

  utils::StrideFeedback::Instance().Record(device, "SplitForward",
                                           utils::StrideEventKind::kZeroCopyHit);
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
  std::shared_ptr<Tensor> first_valid = nullptr;
  for (const auto &g : grad_outputs) {
    if (g) {
      first_valid = g;
      break;
    }
  }
  CHECK(first_valid != nullptr) << "Split::Backward received all-null gradients";
  const Device device = first_valid->GetDevice();

  if (used_legacy_ || !utils::StrideModeGuard::IsEnabled()) {
    utils::StrideFeedback::Instance().Record(
        device.type(), "SplitBackward",
        utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    std::vector<std::shared_ptr<Tensor>> contig_grads;
    contig_grads.reserve(grad_outputs.size());
    for (const auto &g : grad_outputs) {
      contig_grads.push_back(g && !g->IsContiguous() ? g->Contiguous() : g);
    }
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
        contig_grads)};
  }

  auto grad_input =
      std::make_shared<Tensor>(input_dims_, first_valid->Dtype(), device);
  grad_input->Fill(0.0);

  const int64_t norm_dim =
      NormalizeDim(dim_, static_cast<int64_t>(input_dims_.size()));
  const int64_t dim_size = input_dims_[static_cast<size_t>(norm_dim)];
  const auto &dst_strides = grad_input->Strides();

  int64_t start = 0;
  for (size_t i = 0; i < grad_outputs.size() && start < dim_size; ++i) {
    const int64_t len = std::min<int64_t>(split_size_, dim_size - start);
    if (grad_outputs[i] && grad_outputs[i]->NumElements() > 0) {
      std::vector<int64_t> sub_sizes = input_dims_;
      sub_sizes[static_cast<size_t>(norm_dim)] = len;
      const int64_t sub_offset =
          grad_input->StorageOffset() +
          start * dst_strides[static_cast<size_t>(norm_dim)];
      auto dst_slice = Tensor::MakeView(*grad_input, sub_offset,
                                        std::move(sub_sizes), dst_strides);
      dst_slice->CopyFrom(*grad_outputs[i]);
    }
    start += len;
  }

  utils::StrideFeedback::Instance().Record(
      device.type(), "SplitBackward", utils::StrideEventKind::kZeroCopyHit);
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();
  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(utils::EnsureLayout(
        "StackForward", t, utils::StrideSupportLevel::kContiguousOnly));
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
  const auto grad_output = utils::EnsureLayout(
      "StackBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();
  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(utils::EnsureLayout(
        "ConcatForward", t, utils::StrideSupportLevel::kContiguousOnly));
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
  const auto grad_output = utils::EnsureLayout(
      "ConcatBackward", grad_outputs[0],
      utils::StrideSupportLevel::kContiguousOnly);

  auto device = grad_output->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_output, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();

  if (!utils::StrideModeGuard::IsEnabled()) {
    used_legacy_ = true;
    utils::StrideFeedback::Instance().Record(
        device, "SliceForward", utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    auto contig = input->IsContiguous() ? input : input->Contiguous();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SliceForward"}, contig, starts_, ends_, steps_)};
  }

  used_legacy_ = false;
  auto spec = ComputeSliceSpec(input->Dims(), input->Strides(), starts_, ends_,
                               steps_);
  utils::StrideFeedback::Instance().Record(device, "SliceForward",
                                           utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, input->StorageOffset() + spec.offset_delta,
                           std::move(spec.sizes), std::move(spec.strides))};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  if (used_legacy_) {
    ctx_.SaveForBackward({input});
  }
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const Device device = grad_output->GetDevice();

  if (used_legacy_ || !utils::StrideModeGuard::IsEnabled()) {
    auto saved_tensors = ctx_.GetSavedTensors();
    CHECK_EQ(saved_tensors.size(), 1);
    const auto &input = saved_tensors[0];
    utils::StrideFeedback::Instance().Record(
        device.type(), "SliceBackward",
        utils::StrideEventKind::kLegacyOpFallback,
        "INFINITRAIN_STRIDE_VIEW_ENABLE=0");
    auto contig =
        grad_output->IsContiguous() ? grad_output : grad_output->Contiguous();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "SliceBackward"}, contig, input, starts_, ends_,
        steps_)};
  }

  auto grad_input =
      std::make_shared<Tensor>(input_dims_, grad_output->Dtype(), device);
  grad_input->Fill(0.0);

  if (grad_output->NumElements() > 0) {
    auto spec = ComputeSliceSpec(grad_input->Dims(), grad_input->Strides(),
                                 starts_, ends_, steps_);
    auto grad_slice = Tensor::MakeView(
        *grad_input, grad_input->StorageOffset() + spec.offset_delta,
        std::move(spec.sizes), std::move(spec.strides));
    grad_slice->CopyFrom(*grad_output);
  }

  utils::StrideFeedback::Instance().Record(
      device.type(), "SliceBackward", utils::StrideEventKind::kZeroCopyHit);
  return {grad_input};
}

Narrow::Narrow(int64_t dim, int64_t start, int64_t length)
    : Function(kType), dim_(dim), start_(start), length_(length) {}

std::vector<std::shared_ptr<Tensor>> Narrow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();

  const int64_t norm_dim = NormalizeDim(dim_, static_cast<int64_t>(dims.size()));
  const int64_t dim_size = dims[static_cast<size_t>(norm_dim)];
  int64_t norm_start = start_ < 0 ? start_ + dim_size : start_;
  CHECK_GE(norm_start, 0) << "Narrow start out of range: " << start_;
  CHECK_GE(length_, 0) << "Narrow length must be non-negative: " << length_;
  CHECK_LE(norm_start + length_, dim_size)
      << "Narrow [" << norm_start << ", " << norm_start + length_
      << ") exceeds dim size " << dim_size;

  dim_ = norm_dim;
  start_ = norm_start;

  std::vector<int64_t> new_sizes = dims;
  new_sizes[static_cast<size_t>(norm_dim)] = length_;
  const int64_t new_offset =
      input->StorageOffset() +
      (length_ > 0 ? norm_start * strides[static_cast<size_t>(norm_dim)] : 0);

  utils::StrideFeedback::Instance().Record(
      input->GetDevice().type(), "NarrowForward",
      utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, new_offset, std::move(new_sizes), strides)};
}

void Narrow::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Narrow::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const Device device = grad_output->GetDevice();

  auto grad_input =
      std::make_shared<Tensor>(input_dims_, grad_output->Dtype(), device);
  grad_input->Fill(0.0);

  if (grad_output->NumElements() > 0) {
    std::vector<int64_t> sub_sizes = input_dims_;
    sub_sizes[static_cast<size_t>(dim_)] = length_;
    const int64_t sub_offset =
        grad_input->StorageOffset() +
        start_ * grad_input->Strides()[static_cast<size_t>(dim_)];
    auto dst_slice = Tensor::MakeView(*grad_input, sub_offset,
                                      std::move(sub_sizes),
                                      grad_input->Strides());
    dst_slice->CopyFrom(*grad_output);
  }
  return {grad_input};
}

Permute::Permute(const std::vector<int64_t> &dims)
    : Function(kType), dims_(dims) {}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &in_sizes = input->Dims();
  const auto &in_strides = input->Strides();
  const size_t ndim = in_sizes.size();
  CHECK_EQ(dims_.size(), ndim)
      << "Permute dims rank (" << dims_.size()
      << ") must match tensor rank (" << ndim << ")";

  std::vector<bool> seen(ndim, false);
  std::vector<int64_t> new_sizes(ndim);
  std::vector<int64_t> new_strides(ndim);
  inv_dims_.assign(ndim, 0);

  for (size_t i = 0; i < ndim; ++i) {
    const int64_t d = NormalizeDim(dims_[i], static_cast<int64_t>(ndim));
    CHECK(!seen[static_cast<size_t>(d)])
        << "Duplicate dimension " << d << " in Permute";
    seen[static_cast<size_t>(d)] = true;
    new_sizes[i] = in_sizes[static_cast<size_t>(d)];
    new_strides[i] = in_strides[static_cast<size_t>(d)];
    inv_dims_[static_cast<size_t>(d)] = static_cast<int64_t>(i);
  }

  utils::StrideFeedback::Instance().Record(
      input->GetDevice().type(), "PermuteForward",
      utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, input->StorageOffset(), std::move(new_sizes),
                           std::move(new_strides))};
}

void Permute::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &) {}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto &g_sizes = grad_output->Dims();
  const auto &g_strides = grad_output->Strides();
  const size_t ndim = inv_dims_.size();
  CHECK_EQ(g_sizes.size(), ndim);

  std::vector<int64_t> out_sizes(ndim);
  std::vector<int64_t> out_strides(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    const size_t src_dim = static_cast<size_t>(inv_dims_[i]);
    out_sizes[i] = g_sizes[src_dim];
    out_strides[i] = g_strides[src_dim];
  }

  utils::StrideFeedback::Instance().Record(
      grad_output->GetDevice().type(), "PermuteBackward",
      utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*grad_output, grad_output->StorageOffset(),
                           std::move(out_sizes), std::move(out_strides))};
}

View::View(const std::vector<int64_t> &target_dims)
    : Function(kType), target_dims_(target_dims) {}

std::vector<std::shared_ptr<Tensor>> View::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto res = utils::ComputeViewStrides(input->Dims(), input->Strides(),
                                       target_dims_);
  CHECK(res.has_value())
      << "View size " << FormatVec(target_dims_)
      << " is not compatible with input tensor's size "
      << FormatVec(input->Dims()) << " and stride "
      << FormatVec(input->Strides())
      << " (at least one dimension spans across two contiguous subspaces). "
         "Use Reshape() or Contiguous()->View() instead.";

  utils::StrideFeedback::Instance().Record(
      input->GetDevice().type(), "ViewForward",
      utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, input->StorageOffset(),
                           std::move(res->first), std::move(res->second))};
}

void View::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> View::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]->Reshape(input_dims_)};
}

Reshape::Reshape(const std::vector<int64_t> &target_dims)
    : Function(kType), target_dims_(target_dims) {}

std::vector<std::shared_ptr<Tensor>> Reshape::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();

  auto res = utils::ComputeViewStrides(input->Dims(), input->Strides(),
                                       target_dims_);
  if (res.has_value()) {
    utils::StrideFeedback::Instance().Record(
        device, "ReshapeForward", utils::StrideEventKind::kZeroCopyHit);
    return {Tensor::MakeView(*input, input->StorageOffset(),
                             std::move(res->first), std::move(res->second))};
  }

  utils::StrideFeedback::Instance().Record(
      device, "ReshapeForward", utils::StrideEventKind::kContiguousFallback,
      "incompatible strides for zero-copy view");
  auto contig = input->Contiguous();
  auto resolved_sizes =
      utils::InferViewShape(contig->NumElements(), target_dims_);
  auto default_strides = utils::ComputeDefaultStrides(resolved_sizes);
  return {Tensor::MakeView(*contig, contig->StorageOffset(),
                           std::move(resolved_sizes),
                           std::move(default_strides))};
}

void Reshape::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Reshape::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]->Reshape(input_dims_)};
}

Expand::Expand(const std::vector<int64_t> &target_sizes)
    : Function(kType), target_sizes_(target_sizes) {}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto [expanded_sizes, expanded_strides] = utils::InferExpandGeometry(
      input->Dims(), input->Strides(), target_sizes_);

  utils::StrideFeedback::Instance().Record(
      input->GetDevice().type(), "ExpandForward",
      utils::StrideEventKind::kZeroCopyHit);
  return {Tensor::MakeView(*input, input->StorageOffset(),
                           std::move(expanded_sizes),
                           std::move(expanded_strides))};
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

  // Reduce leading dimensions added during Expand.
  while (grad->Dims().size() > input_dims_.size()) {
    grad = utils::EnsureLayout("SumForward", grad,
                               utils::StrideSupportLevel::kFullStride);
    grad = grad->Sum(0, /*keep_dim=*/false);
  }

  // Reduce dimensions that were broadcast from size 1.
  for (size_t d = 0; d < input_dims_.size(); ++d) {
    if (input_dims_[d] == 1 && grad->Dims()[d] > 1) {
      grad = utils::EnsureLayout("SumForward", grad,
                                 utils::StrideSupportLevel::kFullStride);
      grad = grad->Sum(static_cast<int64_t>(d), /*keep_dim=*/true);
    }
  }

  return {grad};
}

Contiguous::Contiguous() : Function(kType) {}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  if (input->IsContiguous()) {
    return {Tensor::MakeView(*input, input->StorageOffset(), input->Dims(),
                             input->Strides())};
  }

  const Device device = input->GetDevice();
  if (Dispatcher::Instance().HasKernel({device.type(), "Contiguous"})) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Contiguous"}, input)};
  }

  // Fallback for non-CUDA backends (e.g. PrivateUse1) without a native
  // Contiguous kernel: copy touched storage span to CPU, run CPU Contiguous,
  // and upload the materialized contiguous buffer back to the target device.
  const size_t num_elements = input->NumElements();
  auto output =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  if (num_elements == 0) {
    return {output};
  }

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto &sizes = input->Dims();
  const auto &strides = input->Strides();
  int64_t max_elem = input->StorageOffset();
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] > 1) {
      max_elem += (sizes[i] - 1) * strides[i];
    }
  }
  const size_t span_elems =
      static_cast<size_t>(max_elem - input->StorageOffset() + 1);
  const size_t span_bytes = span_elems * elem_size;

  auto host_span = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(span_elems)}, input->Dtype(),
      Device());
  {
    core::DeviceGuard guard(device);
    auto *guard_impl = core::GetDeviceGuardImpl(device.type());
    guard_impl->MemcpyAsync(host_span->DataPtr(), input->DataPtr(), span_bytes,
                            core::MemcpyKind::kD2H,
                            guard_impl->GetStream(device));
    guard_impl->SynchronizeDevice(device);
  }

  auto host_view = Tensor::MakeView(*host_span, 0, sizes, strides);
  auto host_contig = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Contiguous"}, host_view);
  {
    core::DeviceGuard guard(device);
    auto *guard_impl = core::GetDeviceGuardImpl(device.type());
    guard_impl->MemcpyAsync(output->DataPtr(), host_contig->DataPtr(),
                            output->SizeInBytes(), core::MemcpyKind::kH2D,
                            guard_impl->GetStream(device));
  }
  return {output};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]};
}

}  // namespace infini_train::autograd
