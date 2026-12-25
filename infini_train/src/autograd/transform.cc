#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <ostream>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::autograd {
namespace {
// Builds a view that swaps two dimensions of the layout metadata. No data is
// moved: the result shares the storage of `input`.
std::shared_ptr<Tensor> MakeTransposedView(const std::shared_ptr<Tensor> &input,
                                           int64_t dim0, int64_t dim1) {
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  dim0 = dim0 < 0 ? dim0 + ndim : dim0;
  dim1 = dim1 < 0 ? dim1 + ndim : dim1;
  CHECK(dim0 >= 0 && dim0 < ndim && dim1 >= 0 && dim1 < ndim);

  auto dims = input->Dims();
  auto strides = input->Strides();
  std::swap(dims[dim0], dims[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return std::make_shared<Tensor>(*input, 0, dims, strides);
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

  if (utils::LegacyStrideMode()) {
    // Original implementation: move the data through the transpose kernel.
    utils::RecordMaterialized(kType, *input, "INFINI_TRAIN_STRIDE_MODE=legacy");
    auto dense = input->IsContiguous() ? input : input->ContiguousCopy();
    auto device = input->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeForward"}, dense, dim0_, dim1_)};
  }

  utils::RecordZeroCopyView(kType, *input);
  return {MakeTransposedView(input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  if (utils::LegacyStrideMode()) {
    utils::RecordMaterialized(kType, *grad_output,
                              "INFINI_TRAIN_STRIDE_MODE=legacy");
    auto dense = grad_output->IsContiguous() ? grad_output
                                             : grad_output->ContiguousCopy();
    auto device = grad_output->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeBackward"}, dense, dim0_, dim1_)};
  }

  utils::RecordZeroCopyView(kType, *grad_output);
  return {MakeTransposedView(grad_output, dim0_, dim1_)};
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

std::vector<std::shared_ptr<Tensor>> Squeeze::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  CHECK(dim_ >= 0 && dim_ < static_cast<int64_t>(dims.size()));
  CHECK_EQ(dims[dim_], 1) << "Squeeze requires a dimension of size 1";

  // Dropping a size-1 dimension only rewrites the layout metadata.
  std::vector<int64_t> out_dims;
  std::vector<int64_t> out_strides;
  out_dims.reserve(dims.size());
  out_strides.reserve(strides.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (static_cast<int64_t>(i) == dim_) {
      continue;
    }
    out_dims.push_back(dims[i]);
    out_strides.push_back(strides[i]);
  }
  utils::RecordZeroCopyView(kType, *input);
  return {std::make_shared<Tensor>(*input, 0, out_dims, out_strides)};
}

void Squeeze::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Squeeze::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad = grad_outputs[0];
  const auto &dims = grad->Dims();
  const auto &strides = grad->Strides();
  CHECK_EQ(dims.size() + 1, input_dims_.size());

  // Re-insert the squeezed dimension as a view of the gradient.
  std::vector<int64_t> out_dims = dims;
  std::vector<int64_t> out_strides = strides;
  out_dims.insert(out_dims.begin() + dim_, 1);
  out_strides.insert(out_strides.begin() + dim_, 0);
  utils::RecordZeroCopyView(kType, *grad);
  return {std::make_shared<Tensor>(*grad, 0, out_dims, out_strides)};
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
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  CHECK_EQ(starts_.size(), dims.size());
  CHECK_EQ(ends_.size(), dims.size());
  CHECK_EQ(steps_.size(), dims.size());

  // Slicing only rewrites layout metadata: the offset moves to the first
  // selected element and every stride is scaled by the step.
  std::vector<int64_t> out_dims(dims.size());
  std::vector<int64_t> out_strides(dims.size());
  int64_t offset_elements = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_LE(starts_[i], ends_[i]);
    CHECK_GT(steps_[i], 0);
    out_dims[i] = (ends_[i] - starts_[i] + steps_[i] - 1) / steps_[i];
    out_strides[i] = strides[i] * steps_[i];
    offset_elements += starts_[i] * strides[i];
  }

  if (utils::LegacyStrideMode()) {
    // Original implementation: move the selected elements through the slice
    // kernel.
    utils::RecordMaterialized(kType, *input, "INFINI_TRAIN_STRIDE_MODE=legacy");
    auto dense = input->IsContiguous() ? input : input->ContiguousCopy();
    auto device = input->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SliceForward"}, dense, starts_, ends_, steps_)};
  }

  utils::RecordZeroCopyView(kType, *input);
  const size_t offset_bytes =
      static_cast<size_t>(offset_elements) * kDataTypeToSize.at(input->Dtype());
  return {
      std::make_shared<Tensor>(*input, offset_bytes, out_dims, out_strides)};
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

  // The backward kernel reads the incoming gradient through its strides, so a
  // strided gradient is scattered without a dense copy.
  auto grad_output = grad_outputs[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  CHECK_EQ(perm_.size(), dims.size());

  std::vector<int64_t> out_dims(dims.size());
  std::vector<int64_t> out_strides(strides.size());
  for (size_t i = 0; i < perm_.size(); ++i) {
    const int64_t src = perm_[i];
    CHECK(src >= 0 && src < static_cast<int64_t>(dims.size()));
    out_dims[i] = dims[src];
    out_strides[i] = strides[src];
  }
  auto view = std::make_shared<Tensor>(*input, 0, out_dims, out_strides);

  if (utils::LegacyStrideMode()) {
    utils::RecordMaterialized(kType, *input, "INFINI_TRAIN_STRIDE_MODE=legacy");
    return {view->ContiguousCopy()};
  }
  utils::RecordZeroCopyView(kType, *input);
  return {view};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad = grad_outputs[0];
  const auto &dims = grad->Dims();
  const auto &strides = grad->Strides();
  CHECK_EQ(perm_.size(), dims.size());

  // The gradient of a permutation is the inverse permutation.
  std::vector<int64_t> inverse(perm_.size());
  for (size_t i = 0; i < perm_.size(); ++i) {
    inverse[perm_[i]] = static_cast<int64_t>(i);
  }

  std::vector<int64_t> out_dims(dims.size());
  std::vector<int64_t> out_strides(strides.size());
  for (size_t i = 0; i < inverse.size(); ++i) {
    out_dims[i] = dims[inverse[i]];
    out_strides[i] = strides[inverse[i]];
  }
  auto view = std::make_shared<Tensor>(*grad, 0, out_dims, out_strides);

  if (utils::LegacyStrideMode()) {
    utils::RecordMaterialized(kType, *grad, "INFINI_TRAIN_STRIDE_MODE=legacy");
    return {view->ContiguousCopy()};
  }
  utils::RecordZeroCopyView(kType, *grad);
  return {view};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  CHECK_GE(sizes_.size(), dims.size());
  const size_t extra = sizes_.size() - dims.size();

  std::vector<int64_t> out_dims = sizes_;
  std::vector<int64_t> out_strides(sizes_.size(), 0);
  for (size_t i = 0; i < dims.size(); ++i) {
    const int64_t in_dim = dims[i];
    const int64_t out_dim = sizes_[i + extra];
    CHECK(in_dim == out_dim || in_dim == 1)
        << "Expand cannot broadcast a dimension of size " << in_dim << " to "
        << out_dim;
    out_strides[i + extra] = in_dim == 1 ? 0 : strides[i];
  }
  auto view = std::make_shared<Tensor>(*input, 0, out_dims, out_strides);

  if (utils::LegacyStrideMode()) {
    utils::RecordMaterialized(kType, *input, "INFINI_TRAIN_STRIDE_MODE=legacy");
    return {view->ContiguousCopy()};
  }
  utils::RecordZeroCopyView(kType, *input);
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
  CHECK_GE(grad->Dims().size(), input_dims_.size());
  const size_t extra = grad->Dims().size() - input_dims_.size();

  // Broadcast gradients are accumulated back onto the broadcast dimensions.
  for (size_t i = 0; i < extra; ++i) {
    grad = grad->Sum(0, false);
  }
  for (size_t i = 0; i < input_dims_.size(); ++i) {
    if (input_dims_[i] == 1 && grad->Dims()[i] > 1) {
      grad = grad->Sum(static_cast<int64_t>(i), true);
    }
  }
  return {grad};
}

bool Transpose::AllowsNonContiguousInputs() const { return true; }
bool Transpose::IsLayoutOnlyView() const { return true; }
bool RepeatInterleave::AllowsNonContiguousInputs() const { return true; }
bool Squeeze::AllowsNonContiguousInputs() const { return true; }
bool Squeeze::IsLayoutOnlyView() const { return true; }
bool Slice::AllowsNonContiguousInputs() const { return true; }
bool Slice::IsLayoutOnlyView() const { return true; }
bool Permute::AllowsNonContiguousInputs() const { return true; }
bool Permute::IsLayoutOnlyView() const { return true; }
bool Expand::AllowsNonContiguousInputs() const { return true; }
bool Expand::IsLayoutOnlyView() const { return true; }
}  // namespace infini_train::autograd
