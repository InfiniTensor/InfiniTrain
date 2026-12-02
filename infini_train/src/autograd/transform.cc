#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using TensorList = std::vector<TensorPtr>;
using Shape = std::vector<int64_t>;
TensorPtr Transposed(const TensorPtr &input, int64_t first, int64_t second) {
  auto sizes = input->Dims(), strides = input->Strides();
  if (first < 0) first += sizes.size();
  if (second < 0) second += sizes.size();
  std::swap(sizes.at(first), sizes.at(second));
  std::swap(strides.at(first), strides.at(second));
  return input->AsStrided(sizes, strides, input->StorageOffset());
}
}  // namespace

bool Split::AcceptsMissingOutputGrads() const { return true; }

TensorList Expand::Forward(const TensorList &inputs) {
  auto input = inputs.at(0);
  input_dims_ = input->Dims();
  CHECK_GE(sizes_.size(), input_dims_.size());
  const size_t extra = sizes_.size() - input_dims_.size();
  Shape strides(sizes_.size());
  auto result = input;
  for (size_t axis = sizes_.size(); axis-- > 0;) {
    const bool added = axis < extra;
    const auto size = added ? 1 : input_dims_[axis - extra];
    if (sizes_[axis] == -1 && !added) sizes_[axis] = size;
    CHECK_GE(sizes_[axis], 0);
    CHECK(size == sizes_[axis] || size == 1)
        << "Expand non-singleton dimension";
    if (!added)
      strides[axis] = input->Strides()[axis - extra];
    else if (axis + 1 < sizes_.size())
      CHECK(!__builtin_mul_overflow(strides[axis + 1], sizes_[axis + 1],
                                    &strides[axis]));
    if (size != sizes_[axis]) strides[axis] = 0;
  }
  if (input->UseViewPath())
    return {input->AsStrided(sizes_, strides, input->StorageOffset())};
  NoGradGuard guard;
  if (std::find(sizes_.begin(), sizes_.end(), 0) != sizes_.end())
    return {
        std::make_shared<Tensor>(sizes_, input->Dtype(), input->GetDevice())};
  for (size_t axis = 0; axis < extra; ++axis) result = result->Unsqueeze(0);
  for (size_t axis = 0; axis < sizes_.size(); ++axis) {
    if (result->Dims()[axis] != sizes_[axis])
      result = result->RepeatInterleave(sizes_[axis], axis);
  }
  return {result->Detach()};
}

TensorList Expand::Backward(const TensorList &grads) {
  auto grad = grads.at(0);
  if (!grad->NumElements()) {
    auto result =
        std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
    if (result->NumElements()) result->Fill(0);
    return {result};
  }
  const size_t extra = sizes_.size() - input_dims_.size();
  for (size_t axis = sizes_.size(); axis-- > 0;) {
    if (sizes_[axis] != (axis < extra ? 1 : input_dims_[axis - extra]))
      grad = grad->Sum(axis, true);
  }
  return {grad->Reshape(input_dims_)};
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
  if (input->UseViewPath()) return {Transposed(input, dim0_, dim1_)};

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeForward"}, input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  if (grad_output->UseViewPath())
    return {Transposed(grad_output, dim0_, dim1_)};

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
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
  const auto size = input->Dims().at(dim_);
  CHECK(split_size_ > 0 || (size == 0 && split_size_ == 0));
  TensorList outputs;
  if (!size) {
    for (int index = 0; index < empty_chunks_; ++index) {
      outputs.push_back(input->UseViewPath()
                            ? input->AsStrided(input->Dims(), input->Strides(),
                                               input->StorageOffset())
                            : std::make_shared<Tensor>(input->Dims(),
                                                       input->Dtype(),
                                                       input->GetDevice()));
    }
    return outputs;
  }
  if (input->UseViewPath()) {
    for (int64_t start = 0; start < size;) {
      auto shape = input->Dims();
      shape[dim_] = std::min(split_size_, size - start);
      int64_t delta, offset;
      CHECK(!__builtin_mul_overflow(start, input->Strides()[dim_], &delta));
      CHECK(!__builtin_add_overflow(input->StorageOffset(), delta, &offset));
      outputs.push_back(input->AsStrided(shape, input->Strides(), offset));
      start += shape[dim_];
    }
    return outputs;
  }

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
  auto blocks = grad_outputs;
  const auto first =
      *std::find_if(blocks.begin(), blocks.end(),
                    [](const auto &grad) { return grad != nullptr; });
  const auto device = first->GetDevice();
  if (first->UseViewPath()) {
    int64_t consumed = 0;
    bool adjacent = true;
    for (const auto &block : blocks) {
      if (!block || !first->SharesStorage(*block) ||
          first->Strides() != block->Strides() ||
          block->StorageOffset() - first->StorageOffset() !=
              consumed * first->Strides()[dim_]) {
        adjacent = false;
        break;
      }
      consumed += block->Dims()[dim_];
    }
    if (adjacent)
      return {first->AsStrided(input_dims_, first->Strides(),
                               first->StorageOffset())};
  }
  if (!input_dims_[dim_])
    return {std::make_shared<Tensor>(input_dims_, first->Dtype(), device)};
  for (int64_t index = 0; index < blocks.size(); ++index) {
    if (blocks[index]) continue;
    auto shape = input_dims_;
    shape[dim_] = std::min(split_size_, shape[dim_] - index * split_size_);
    blocks[index] = std::make_shared<Tensor>(shape, first->Dtype(), device);
    blocks[index]->Fill(0);
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      blocks)};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  const auto &first = input_tensors.front();
  if (first->UseViewPath()) {
    auto dims = first->Dims(), strides = first->Strides();
    const int64_t axis =
        dim_ < 0 ? dim_ + static_cast<int64_t>(dims.size()) + 1 : dim_;
    CHECK_GE(axis, 0);
    CHECK_LE(axis, dims.size());
    const auto gap = input_tensors[1]->StorageOffset() - first->StorageOffset();
    bool affine = gap >= 0;
    auto previous = first;
    for (size_t index = 1; affine && index < input_tensors.size(); ++index) {
      const auto &next = input_tensors[index];
      affine = first->SharesStorage(*next) && dims == next->Dims() &&
               strides == next->Strides() &&
               next->StorageOffset() - previous->StorageOffset() == gap;
      previous = next;
    }
    if (affine) {
      dims.insert(dims.begin() + axis, input_tensors.size());
      strides.insert(strides.begin() + axis, gap);
      return {first->AsStrided(dims, strides, first->StorageOffset())};
    }
  }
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
  if (grad_output->UseViewPath()) {
    const auto rank = static_cast<int64_t>(grad_output->Dims().size());
    const auto axis = dim_ < 0 ? dim_ + rank : dim_;
    auto strides = grad_output->Strides();
    const auto gap = strides.at(axis);
    strides.erase(strides.begin() + axis);
    TensorList grads;
    for (int64_t index = 0; index < grad_output->Dims()[axis]; ++index)
      grads.push_back(grad_output->AsStrided(
          input_dims_, strides, grad_output->StorageOffset() + index * gap));
    return grads;
  }
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ConcatForward"}, input_tensors, dim_)};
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
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "ConcatBackward"}, grad_output, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto sizes = input->Dims(), strides = input->Strides();
  CHECK_EQ(sizes.size(), starts_.size());
  CHECK_EQ(sizes.size(), ends_.size());
  CHECK_EQ(sizes.size(), steps_.size());
  const bool view = input->UseViewPath();
  int64_t offset = view ? input->StorageOffset() : 0;
  for (size_t axis = 0; axis < sizes.size(); ++axis) {
    CHECK_GT(steps_[axis], 0);
    const auto normalize = [&](int64_t value) {
      return std::clamp<int64_t>(value < 0 ? value + sizes[axis] : value, 0,
                                 sizes[axis]);
    };
    const auto start = starts_[axis] = normalize(starts_[axis]);
    const auto end = ends_[axis] = std::max(start, normalize(ends_[axis]));
    sizes[axis] = end == start ? 0 : 1 + (end - start - 1) / steps_[axis];
    if (view) {
      int64_t delta;
      CHECK(!__builtin_mul_overflow(start, strides[axis], &delta));
      CHECK(!__builtin_add_overflow(offset, delta, &offset));
      CHECK(
          !__builtin_mul_overflow(strides[axis], steps_[axis], &strides[axis]));
    }
  }
  if (view) return {input->AsStrided(sizes, strides, offset)};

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
  if (input->UseViewPath()) {
    if (input->Dims() == grad_output->Dims()) return {grad_output->Detach()};
    auto result = std::make_shared<Tensor>(input->Dims(), grad_output->Dtype(),
                                           input->GetDevice());
    if (result->NumElements()) result->Fill(0);
    if (grad_output->NumElements()) {
      auto target = result->Slice(starts_, ends_, steps_);
      Dispatcher::Instance().Call<void>({device, "StridedCopyInto"},
                                        grad_output, target);
    }
    return {result};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
