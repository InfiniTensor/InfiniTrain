#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <ostream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
// A reshaped dimension can split a contiguous stride block, but cannot
// combine blocks separated by gaps in storage.
std::optional<std::vector<int64_t>> ViewStrides(
    const Tensor &input, const std::vector<int64_t> &shape) {
  if (shape == input.Dims()) return input.Strides();
  if (input.IsContiguous()) return ComputeStrides(shape);
  std::vector<int64_t> strides(shape.size());
  int64_t out = static_cast<int64_t>(shape.size()) - 1;
  int64_t block = 1;
  int64_t inner_stride = input.Strides().back();
  for (int64_t in = static_cast<int64_t>(input.Dims().size()) - 1; in >= 0;
       --in) {
    block *= input.Dims()[in];
    if (in > 0 && (input.Dims()[in - 1] == 1 ||
                   input.Strides()[in - 1] == block * inner_stride))
      continue;
    // Match whole output dimensions to this block, from right to left.
    // A singleton can be assigned even after the block has been consumed.
    int64_t used = 1;
    while (out >= 0 && (used < block || shape[out] == 1)) {
      strides[out] = used * inner_stride;
      used *= shape[out--];
    }
    if (used != block) return std::nullopt;
    if (in > 0) inner_stride = input.Strides()[in - 1];
    block = 1;
  }
  if (out != -1) return std::nullopt;
  return strides;
}

void InferShape(std::vector<int64_t> &shape, size_t numel) {
  int64_t product = 1;
  int64_t inferred = -1;
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto extent = shape[i];
    if (extent == -1) {
      CHECK_EQ(inferred, -1) << "Multiple inferred dimensions";
      inferred = static_cast<int64_t>(i);
    } else {
      CHECK_GE(extent, 0);
      CHECK(extent == 0 ||
            product <= std::numeric_limits<int64_t>::max() / extent);
      product *= extent;
    }
  }
  if (inferred >= 0) {
    CHECK(product > 0 && numel % product == 0)
        << "Ambiguous or invalid inferred dimension";
    shape[inferred] = numel / product;
  } else {
    CHECK_EQ(static_cast<size_t>(product), numel);
  }
}

std::shared_ptr<Tensor> DenseCopy(const Tensor &input) {
  auto result =
      std::make_shared<Tensor>(input.Dims(), input.Dtype(), input.GetDevice());
  result->CopyFrom(input);
  return result;
}

// The shape is already resolved. Backward must consider the gradient's own
// strides, even when the forward was a zero-copy view.
std::shared_ptr<Tensor> ReshapeStorage(const Tensor &input,
                                       const std::vector<int64_t> &shape) {
  if (auto strides = ViewStrides(input, shape)) {
    return std::make_shared<Tensor>(input, 0, shape, *strides);
  }
  auto dense = DenseCopy(input);
  return std::make_shared<Tensor>(*dense, 0, shape);
}

std::shared_ptr<Tensor> PermuteStorage(const Tensor &input,
                                       const std::vector<int64_t> &order) {
  std::vector<int64_t> dims, strides;
  dims.reserve(order.size());
  strides.reserve(order.size());
  for (const auto axis : order) {
    dims.push_back(input.Dims()[axis]);
    strides.push_back(input.Strides()[axis]);
  }
  return std::make_shared<Tensor>(input, 0, dims, strides);
}
std::shared_ptr<Tensor> TransposeStorage(const Tensor &input, int64_t first,
                                         int64_t second) {
  const int64_t rank = input.Dims().size();
  if (first < 0) first += rank;
  if (second < 0) second += rank;
  CHECK(first >= 0 && first < rank && second >= 0 && second < rank);
  std::vector<int64_t> order(rank);
  std::iota(order.begin(), order.end(), 0);
  std::swap(order[first], order[second]);
  return PermuteStorage(input, order);
}

size_t AddScaledOffset(size_t base, int64_t index, size_t stride) {
  CHECK(stride == 0 ||
        static_cast<size_t>(index) <=
            (std::numeric_limits<size_t>::max() - base) / stride);
  return base + static_cast<size_t>(index) * stride;
}

std::shared_ptr<Tensor> SliceStorage(const Tensor &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  auto shape = input.Dims();
  auto strides = input.Strides();
  size_t offset = 0;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    const auto length = ends[axis] - starts[axis];
    shape[axis] = length / steps[axis] + (length % steps[axis] != 0);
    offset = AddScaledOffset(offset, starts[axis], strides[axis]);
    CHECK(strides[axis] == 0 ||
          steps[axis] <= std::numeric_limits<int64_t>::max() / strides[axis]);
    strides[axis] *= steps[axis];
  }
  CHECK_LE(offset, std::numeric_limits<size_t>::max() /
                       kDataTypeToSize.at(input.Dtype()));
  return std::make_shared<Tensor>(
      input, offset * kDataTypeToSize.at(input.Dtype()), shape, strides);
}

std::shared_ptr<Tensor> SplitPart(const Tensor &input, int dim, int64_t start,
                                  int64_t size) {
  auto shape = input.Dims();
  shape[dim] = size;
  const auto elements = AddScaledOffset(0, start, input.Strides()[dim]);
  const auto width = kDataTypeToSize.at(input.Dtype());
  CHECK_LE(elements, std::numeric_limits<size_t>::max() / width);
  const size_t offset = elements * width;
  return std::make_shared<Tensor>(input, offset, shape, input.Strides());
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

bool View::SupportsStridedInput(const Tensor &) const { return true; }
bool View::SupportsStridedGradOutput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> View::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = *inputs[0];
  InferShape(shape_, input.NumElements());
  if (strides_) {
    return {std::make_shared<Tensor>(input, 0, shape_, *strides_)};
  }
  auto strides = ViewStrides(input, shape_);
  CHECK(strides) << "View cannot merge dimensions across a stride gap";
  return {std::make_shared<Tensor>(input, 0, shape_, *strides)};
}

void View::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                        const std::vector<std::shared_ptr<Tensor>> &) {
  input_shape_ = inputs[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> View::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  CHECK_EQ(grads.size(), 1);
  return {ReshapeStorage(*grads[0], input_shape_)};
}

bool Reshape::SupportsStridedInput(const Tensor &) const { return true; }
bool Reshape::SupportsStridedGradOutput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Reshape::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = *inputs[0];
  InferShape(shape_, input.NumElements());
  return {ReshapeStorage(input, shape_)};
}

void Reshape::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                           const std::vector<std::shared_ptr<Tensor>> &) {
  input_shape_ = inputs[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Reshape::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  CHECK_EQ(grads.size(), 1);
  return {ReshapeStorage(*grads[0], input_shape_)};
}

bool Contiguous::SupportsStridedInput(const Tensor &) const { return true; }
bool Contiguous::SupportsStridedGradOutput(const Tensor &) const {
  return true;
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  return {input->IsContiguous() ? input : DenseCopy(*input)};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  CHECK_EQ(grads.size(), 1);
  return {grads[0]};
}

bool Transpose::SupportsStridedInput(const Tensor &) const { return true; }
bool Transpose::SupportsStridedGradOutput(const Tensor &) const { return true; }
bool Permute::SupportsStridedGradOutput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return {TransposeStorage(*inputs.at(0), dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  return {TransposeStorage(*grads.at(0), dim0_, dim1_)};
}

bool Permute::SupportsStridedInput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto &input = input_tensors[0];
  CHECK_EQ(order_.size(), input->Dims().size());
  const auto rank = static_cast<int64_t>(order_.size());
  inverse_.assign(rank, -1);
  for (int64_t i = 0; i < rank; ++i) {
    auto &axis = order_[i];
    if (axis < 0) axis += rank;
    CHECK_GE(axis, 0);
    CHECK_LT(axis, rank);
    CHECK_EQ(inverse_[axis], -1) << "Duplicate permutation axis";
    inverse_[axis] = i;
  }
  return {PermuteStorage(*input, order_)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {PermuteStorage(*grad_outputs[0], inverse_)};
}

bool Expand::SupportsStridedGradOutput(const Tensor &input) const {
  return input.GetDevice().IsCUDA() && input.Dims().size() <= 8;
}

bool Expand::SupportsStridedInput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  input_shape_ = input->Dims();
  reduced_axes_.clear();
  CHECK_GE(shape_.size(), input_shape_.size());
  const auto padding = shape_.size() - input_shape_.size();
  std::vector<int64_t> strides(shape_.size());
  for (size_t i = 0; i < shape_.size(); ++i) {
    const auto current = i < padding ? 1 : input_shape_[i - padding];
    if (shape_[i] == -1 && i >= padding) shape_[i] = current;
    CHECK_GE(shape_[i], 0);
    CHECK(current == 1 || current == shape_[i]) << "Expand extent mismatch";
    if (i >= padding && current == shape_[i]) {
      strides[i] = input->Strides()[i - padding];
    }
    if (current != shape_[i]) reduced_axes_.push_back(static_cast<int64_t>(i));
  }
  for (size_t i = padding; i-- > 0;) {
    if (shape_[i] == 1 && i + 1 < shape_.size()) {
      CHECK(shape_[i + 1] == 0 ||
            strides[i + 1] <=
                std::numeric_limits<int64_t>::max() / shape_[i + 1]);
      strides[i] = shape_[i + 1] * strides[i + 1];
    }
  }
  return {std::make_shared<Tensor>(*input, 0, shape_, strides)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  auto grad = grads.at(0);
  if (grad->NumElements() == 0) {
    auto empty = std::make_shared<Tensor>(input_shape_, grad->Dtype(),
                                          grad->GetDevice());
    if (empty->NumElements() > 0) empty->Fill(0.0f);
    return {empty};
  }
  const auto dtype = grad->Dtype();
  const bool low_precision =
      dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16;
  if (low_precision && reduced_axes_.size() > 1 && grad->GetDevice().IsCUDA() &&
      grad->Dims().size() <= 8) {
    size_t repeats = 1;
    for (auto axis : reduced_axes_) repeats *= grad->Dims()[axis];
    const size_t rows = grad->NumElements() / repeats;
    // A block per output underfills the GPU on very long reductions with few
    // rows. Keep the parallel staged reduction for that regime; both paths
    // round only once.
    if (rows >= 128 || repeats <= 8192) {
      VLOG(2) << "Expand backward path=joint-fp32 rows=" << rows
              << " repeats=" << repeats;
      return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {grad->GetDevice().type(), "SumExpandedGradient"}, grad,
          input_shape_)};
    }
    VLOG(2) << "Expand backward path=staged-fp32 rows=" << rows
            << " repeats=" << repeats;
  }
  const bool promote =
      low_precision && !reduced_axes_.empty() &&
      (!grad->GetDevice().IsCUDA() || reduced_axes_.size() > 1);
  if (promote)
    grad = std::make_shared<Tensor>(grad->ToData(DataType::kFLOAT32));
  for (const auto axis : reduced_axes_) {
    if (grad->GetDevice().IsCUDA()) {
      auto reduced_shape = grad->Dims();
      reduced_shape[axis] = 1;
      auto kernel = Dispatcher::Instance().GetKernel(
          {grad->GetDevice().type(), "RepeatInterleaveBackward"});
      grad =
          kernel.Call<std::shared_ptr<Tensor>, const std::shared_ptr<Tensor> &,
                      const std::vector<int64_t> &, int64_t>(
              grad, reduced_shape, axis);
    } else {
      grad = grad->Sum(axis, true);
    }
  }
  if (promote) grad = std::make_shared<Tensor>(grad->ToData(dtype));
  return {grad->Reshape(input_shape_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  mask_ = mask_->Contiguous();
  ctx_.SaveForBackward({mask_});
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask_, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, ctx_.GetSavedTensors().at(0))};
}

bool RepeatInterleave::SupportsStridedInput(const Tensor &input) const {
  return input.GetDevice().IsCUDA() && input.Dims().size() == 4;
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

bool Split::SupportsStridedInput(const Tensor &) const { return true; }
bool Split::SupportsStridedGradOutput(const Tensor &) const { return true; }
bool Split::AllowsUnusedOutputs() const { return true; }

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = *inputs.at(0);
  const int rank = input.Dims().size();
  if (dim_ < 0) dim_ += rank;
  CHECK(dim_ >= 0 && dim_ < rank);
  const auto extent = input.Dims()[dim_];
  if (split_size_ >= 0) {
    CHECK(split_size_ > 0 || extent == 0);
    sizes_.clear();
    if (extent == 0) sizes_.push_back(0);
    for (int64_t start = 0; start < extent;) {
      sizes_.push_back(std::min(split_size_, extent - start));
      start += sizes_.back();
    }
  }
  std::vector<std::shared_ptr<Tensor>> outputs;
  int64_t start = 0;
  for (auto size : sizes_) {
    CHECK(size >= 0 && size <= extent - start);
    outputs.push_back(SplitPart(input, dim_, start, size));
    start += size;
  }
  CHECK_EQ(start, extent);
  return outputs;
}

void Split::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                         const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = inputs.at(0)->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  const auto first =
      std::find_if(grads.begin(), grads.end(),
                   [](const auto &grad) { return grad != nullptr; });
  CHECK(first != grads.end());
  auto dtype = (*first)->Dtype();
  for (const auto &g : grads)
    if (g && g->Dtype() == DataType::kFLOAT32) dtype = g->Dtype();
  auto grad =
      std::make_shared<Tensor>(input_dims_, dtype, (*first)->GetDevice());
  if (grad->NumElements() == 0) return {grad};
  CHECK_EQ(grads.size(), sizes_.size());
  const bool pack_last_dim =
      grad->GetDevice().IsCUDA() &&
      (sizes_.size() == 2 || sizes_.size() == 3) &&
      dim_ + 1 == static_cast<int>(input_dims_.size()) &&
      std::all_of(grads.begin(), grads.end(), [dtype](const auto &g) {
        return !g || (g->IsContiguous() && g->Dtype() == dtype);
      });
  if (pack_last_dim) {
    VLOG(2) << "layout_write stage=" << LayoutRegion::Current()
            << " op=PackLastDimGradient bytes=" << grad->SizeInBytes();
    Dispatcher::Instance().Call<void>(
        {grad->GetDevice().type(), "PackQKVGradient"}, grad, grads,
        std::array<int64_t, 3>{sizes_[0], sizes_[1],
                               sizes_.size() == 3 ? sizes_[2] : 0});
    return {grad};
  }
  int64_t start = 0;
  for (size_t i = 0; i < grads.size(); ++i) {
    auto part = SplitPart(*grad, dim_, start, sizes_[i]);
    if (grads[i]) {
      if (grads[i]->Dtype() == dtype)
        part->CopyFrom(grads[i]);
      else
        part->CopyFrom(grads[i]->To(dtype));
    } else
      part->Fill(0.f);
    start += sizes_[i];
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

bool Stack::SupportsStridedGradOutput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  const int64_t axis =
      dim_ < 0 ? dim_ + static_cast<int64_t>(grad_output->Dims().size()) : dim_;
  auto strides = grad_output->Strides();
  const size_t step = strides[axis] * kDataTypeToSize.at(grad_output->Dtype());
  strides.erase(strides.begin() + axis);
  std::vector<std::shared_ptr<Tensor>> parts;
  for (int64_t i = 0; i < grad_output->Dims()[axis]; ++i) {
    const size_t offset = grad_output->NumElements() == 0 ? 0 : i * step;
    parts.push_back(
        std::make_shared<Tensor>(*grad_output, offset, input_dims_, strides));
  }
  return parts;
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

bool Slice::SupportsStridedInput(const Tensor &) const { return true; }
bool Slice::SupportsStridedGradOutput(const Tensor &) const { return true; }

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = *inputs.at(0);
  const auto &shape = input.Dims();
  CHECK_EQ(starts_.size(), shape.size());
  CHECK_EQ(ends_.size(), shape.size());
  CHECK_EQ(steps_.size(), shape.size());
  for (size_t d = 0; d < shape.size(); ++d) {
    CHECK_GT(steps_[d], 0);
    auto normalize = [&](int64_t index) {
      return std::clamp(index < 0 ? shape[d] + index : index, int64_t{0},
                        shape[d]);
    };
    starts_[d] = normalize(starts_[d]);
    ends_[d] = std::max(starts_[d], normalize(ends_[d]));
  }
  return {SliceStorage(input, starts_, ends_, steps_)};
}

void Slice::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                         const std::vector<std::shared_ptr<Tensor>> &) {
  input_shape_ = inputs.at(0)->Dims();
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  const auto &grad = grads.at(0);
  auto result =
      std::make_shared<Tensor>(input_shape_, grad->Dtype(), grad->GetDevice());
  if (result->NumElements() != grad->NumElements()) result->Fill(0.f);
  SliceStorage(*result, starts_, ends_, steps_)->CopyFrom(grad);
  return {result};
}

}  // namespace infini_train::autograd
