#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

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

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Indices = std::vector<int64_t>;

// A backend may implement only the forward copy. Check each optional
// kernel when needed, before GetKernel's fatal lookup.
const KernelFunction &CopyKernel(const Device &device, const char *name) {
  auto &dispatcher = Dispatcher::Instance();
  if (!dispatcher.HasKernel({device.type(), name}))
    throw std::invalid_argument(std::string("missing copy kernel: ") + name);
  return dispatcher.GetKernel({device.type(), name});
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  const auto device = input->GetDevice();
  use_alias_ = layout_options_.shared_views && SupportsSharedViews(device);
  if (use_alias_) return {input->TransposeAlias(dim0_, dim1_)};
  const auto dim0 = input->NormalizeAxis(dim0_);
  const auto dim1 = input->NormalizeAxis(dim1_);
  if (device.IsCPU() && input->Dtype() != DataType::kFLOAT32)
    throw std::invalid_argument("CPU Transpose requires FP32");
  if (device.IsCUDA() && input->Dims().size() > kMaxCudaLayoutRank)
    throw std::invalid_argument("unsupported CUDA Transpose rank");
  if (!input->NumElements()) {
    auto dims = input->Dims();
    std::swap(dims[dim0], dims[dim1]);
    return {std::make_shared<Tensor>(dims, input->Dtype(), device)};
  }
  return {CopyKernel(device, "TransposeForward")
              .Call<TensorPtr, const TensorPtr &, int64_t, int64_t>(input, dim0,
                                                                    dim1)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  if (use_alias_) return {grad_output->TransposeAlias(dim0_, dim1_)};
  if (!grad_output->NumElements()) return Forward(grad_outputs);
  return {CopyKernel(grad_output->GetDevice(), "TransposeBackward")
              .Call<TensorPtr, const TensorPtr &, int64_t, int64_t>(
                  grad_output, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  if (!layout_options_.shared_views)
    throw std::logic_error("Permute requires shared views");
  return {input_tensors[0]->PermuteAlias(dims_, /*inverse=*/false)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {grad_outputs[0]->PermuteAlias(dims_, /*inverse=*/true)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask_, value_)};
}

void Mask::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                        const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({mask_});
  mask_.reset();
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  auto mask = ctx_.GetSavedTensors().at(0);

  auto device = grad_output->GetDevice().type();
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
  // A shared transpose can return a strided seed to this dense kernel.
  auto grad_output = grad_outputs[0]->Contiguous();
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  if (layout_options_.shared_views) input->CheckViewInput();
  axis_ = input->NormalizeAxis(dim_);
  const auto n = dims[axis_];
  if (split_size_) {
    const auto width = *split_size_;
    if (width <= 0) throw std::invalid_argument("Split size must be positive");
    const auto count = n ? 1 + (n - 1) / width : 1;
    if (count > INT32_MAX) throw std::overflow_error("too many Split outputs");
    if (!layout_options_.shared_views && input->NumElements()) {
      const auto device = input->GetDevice();
      if ((device.IsCPU() && input->Dtype() != DataType::kFLOAT32) ||
          input->NumElements() > INT32_MAX)
        throw std::invalid_argument("unsupported legacy Split input");
      return Dispatcher::Instance()
          .GetKernel({device.type(), "SplitForward"})
          .Call<std::vector<std::shared_ptr<Tensor>>,
                const std::shared_ptr<Tensor> &, int64_t, int>(
              input, std::min(n, width), axis_);
    }
    lengths_.assign(count, width);
    lengths_.back() = n - (count - 1) * width;
  } else {
    if (!layout_options_.shared_views)
      throw std::logic_error("Split lengths require shared views");
    if (lengths_.size() > INT32_MAX)
      throw std::overflow_error("too many Split outputs");
    auto remaining = n;
    for (auto length : lengths_) {
      if (length < 0 || length > remaining)
        throw std::invalid_argument("invalid Split length");
      remaining -= length;
    }
    if (remaining)
      throw std::invalid_argument("Split lengths must cover the axis");
  }

  std::vector<std::shared_ptr<Tensor>> parts;
  parts.reserve(lengths_.size());
  auto sizes = dims;
  std::vector<int64_t> starts(dims.size(), 0), steps(dims.size(), 1);
  for (auto length : lengths_) {
    sizes[axis_] = length;
    // The copying kernels require a nonempty launch. Preserve distinct
    // empty outputs for legacy callers as well.
    if (layout_options_.shared_views)
      parts.push_back(input->SliceAlias(starts, sizes, steps));
    else
      parts.push_back(
          std::make_shared<Tensor>(sizes, input->Dtype(), input->GetDevice()));
    starts[axis_] += length;
  }
  return parts;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  dtype_ = input_tensors[0]->Dtype();
  input_dims_ = input_tensors[0]->Dims();
  device_ = input_tensors[0]->GetDevice();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  if (!layout_options_.shared_views) {
    if (std::find(input_dims_.begin(), input_dims_.end(), 0) !=
        input_dims_.end())
      return {std::make_shared<Tensor>(input_dims_, grad_outputs.at(0)->Dtype(),
                                       device_)};
    return {
        Dispatcher::Instance()
            .GetKernel({device_.type(), "SplitBackward"})
            .Call<std::shared_ptr<Tensor>, const std::vector<int64_t> &,
                  int64_t, int, const std::vector<std::shared_ptr<Tensor>> &>(
                input_dims_, std::min(input_dims_[axis_], *split_size_), axis_,
                grad_outputs)};
  }
  if (grad_outputs.size() != lengths_.size())
    throw std::invalid_argument("Split gradient count mismatch");
  // Logical segments are disjoint even if the original input was expanded.
  // Leave the reduction of repeated addresses to its own Expand node.
  auto grad = std::make_shared<Tensor>(input_dims_, dtype_, device_);
  if (std::any_of(grad_outputs.begin(), grad_outputs.end(),
                  [](const auto &dy) { return !dy; }))
    grad->Fill(0.f);
  auto sizes = input_dims_;
  std::vector<int64_t> starts(sizes.size(), 0), steps(sizes.size(), 1);
  for (size_t i = 0; i < lengths_.size(); ++i) {
    sizes[axis_] = lengths_[i];
    if (const auto &dy = grad_outputs[i]) {
      if (dy->GetDevice() != device_ || dy->Dtype() != grad->Dtype() ||
          dy->Dims() != sizes)
        throw std::invalid_argument("invalid Split gradient");
      grad->SliceAlias(starts, sizes, steps)->CopyFrom(dy);
    }
    starts[axis_] += lengths_[i];
  }
  return {grad};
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
  LayoutPlan plan("Stack", true);
  plan.PlanLayout({{*grad_outputs[0], LayoutRole::kRead}}, "StackBackward");
  auto grad_output = plan.PrepareRead(grad_outputs[0], 0);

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
  LayoutPlan plan("Concat", true);
  plan.PlanLayout({{*grad_outputs[0], LayoutRole::kRead}}, "ConcatBackward");
  auto grad_output = plan.PrepareRead(grad_outputs[0], 0);

  auto device = grad_output->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_output, input_dims_list_, dim_);
}

namespace {
// Keep the original arguments intact. A direct Apply can be retried with
// another input, and backward must interpret indices in the parent's shape.
struct SliceRange {
  std::vector<int64_t> starts, ends, steps, sizes;
  bool empty = false;
};

SliceRange NormalizeSlice(const std::vector<int64_t> &dims,
                          const std::vector<int64_t> &starts,
                          const std::vector<int64_t> &ends,
                          const std::vector<int64_t> &steps,
                          bool preserve_strides) {
  if (starts.size() != dims.size() || ends.size() != dims.size() ||
      steps.size() != dims.size())
    throw std::invalid_argument("Slice rank mismatch");
  SliceRange range{starts, ends, steps, dims};
  for (size_t d = 0; d < dims.size(); ++d) {
    auto &start = range.starts[d];
    auto &end = range.ends[d];
    auto &step = range.steps[d];
    if (start < 0) start += dims[d];
    if (end < 0) end += dims[d];
    if (start < 0 || start > end || end > dims[d] || step <= 0)
      throw std::invalid_argument("invalid Slice interval or step");
    const auto length = end - start;
    range.sizes[d] = length / step + (length % step != 0);
    range.empty |= length == 0;
    // Only the shared forward exposes the exact stride. A singleton
    // needs no increment, which could overflow a legacy loop or the
    // stride of the dense gradient after a permutation.
    if (!preserve_strides && range.sizes[d] == 1) {
      end = start + 1;
      step = 1;
    }
  }
  return range;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice();
  use_alias_ = layout_options_.shared_views && SupportsSharedViews(device);
  const auto range =
      NormalizeSlice(input->Dims(), starts_, ends_, steps_, use_alias_);
  if (use_alias_)
    return {input->SliceAlias(range.starts, range.sizes, range.steps)};

  if (device.IsCPU() && input->Dtype() != DataType::kFLOAT32)
    throw std::invalid_argument("CPU Slice requires FP32");
  if (range.empty)
    return {std::make_shared<Tensor>(range.sizes, input->Dtype(), device)};
  if (range.sizes.empty()) return {input->CopyLogical(false)};
  return {
      CopyKernel(device, "SliceForward")
          .Call<TensorPtr, const TensorPtr &, const Indices &, const Indices &,
                const Indices &>(input, range.starts, range.ends, range.steps)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  // In a shared-view graph, saving a legacy kernel's mutable output
  // requires version tracking. Only request it for a live gradient edge.
  if (!use_alias_ && (!layout_options_.shared_views || input->requires_grad()))
    ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  const auto range = NormalizeSlice(input_dims_, starts_, ends_, steps_,
                                    /*preserve_strides=*/false);
  if (grad_output->Dims() != range.sizes)
    throw std::invalid_argument("Slice gradient shape mismatch");
  if (use_alias_ || range.empty) {
    // Scatter into the logical parent using the upstream layout.
    auto grad = std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                         grad_output->GetDevice());
    grad->Fill(0.0f);
    if (!range.empty)
      grad->SliceAlias(range.starts, range.sizes, range.steps)
          ->CopyFrom(grad_output);
    return {grad};
  }
  if (range.sizes.empty()) return {grad_output->CopyLogical(true)};
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  return {CopyKernel(grad_output->GetDevice(), "SliceBackward")
              .Call<TensorPtr, const TensorPtr &, const TensorPtr &,
                    const Indices &, const Indices &, const Indices &>(
                  grad_output, input, range.starts, range.ends, range.steps)};
}

}  // namespace infini_train::autograd
