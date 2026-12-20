#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <stdexcept>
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

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (layout_options_.shared_views)
    return {input->TransposeAlias(dim0_, dim1_)};
  const auto dim0 = input->NormalizeAxis(dim0_);
  const auto dim1 = input->NormalizeAxis(dim1_);
  const auto device = input->GetDevice();
  if (device.IsCPU() && input->Dtype() != DataType::kFLOAT32)
    throw std::invalid_argument("CPU Transpose requires FP32");
  if (device.IsCUDA() && input->Dims().size() > kMaxCudaLayoutRank)
    throw std::invalid_argument("unsupported CUDA Transpose rank");
  if (!input->NumElements()) {
    auto dims = input->Dims();
    std::swap(dims[dim0], dims[dim1]);
    return {std::make_shared<Tensor>(dims, input->Dtype(), device)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "TransposeForward"}, input, dim0, dim1)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  if (layout_options_.shared_views)
    return {grad_output->TransposeAlias(dim0_, dim1_)};
  if (!grad_output->NumElements()) return Forward(grad_outputs);
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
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
  const auto range = NormalizeSlice(input->Dims(), starts_, ends_, steps_,
                                    layout_options_.shared_views);
  if (layout_options_.shared_views)
    return {input->SliceAlias(range.starts, range.sizes, range.steps)};

  const auto device = input->GetDevice();
  if (device.IsCPU() && input->Dtype() != DataType::kFLOAT32)
    throw std::invalid_argument("CPU Slice requires FP32");
  if (range.empty)
    return {std::make_shared<Tensor>(range.sizes, input->Dtype(), device)};
  if (range.sizes.empty()) return {input->CopyLogical(false)};
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SliceForward"}, input, range.starts, range.ends,
      range.steps)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  if (!layout_options_.shared_views) ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  const auto range = NormalizeSlice(input_dims_, starts_, ends_, steps_,
                                    /*preserve_strides=*/false);
  if (grad_output->Dims() != range.sizes)
    throw std::invalid_argument("Slice gradient shape mismatch");
  if (layout_options_.shared_views || range.empty) {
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
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, range.starts, range.ends,
      range.steps)};
}

}  // namespace infini_train::autograd
