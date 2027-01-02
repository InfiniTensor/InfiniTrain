#include "infini_train/include/autograd/transform.h"

#include <algorithm>
#include <cstdlib>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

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
// 归一化维度下标（支持负数）
int64_t NormalizeDim(int64_t dim, int64_t ndim) {
  return dim < 0 ? dim + ndim : dim;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  // 零拷贝视图：交换两个维度的 size 与 stride
  auto dims = input->Dims();
  auto strides = input->Strides();
  const int64_t ndim = static_cast<int64_t>(dims.size());
  const int64_t d0 = NormalizeDim(dim0_, ndim);
  const int64_t d1 = NormalizeDim(dim1_, ndim);
  CHECK_GE(d0, 0);
  CHECK_GE(d1, 0);
  CHECK_LT(d0, ndim);
  CHECK_LT(d1, ndim);
  std::swap(dims[d0], dims[d1]);
  std::swap(strides[d0], strides[d1]);
  return {input->AsStrided(dims, strides, input->StorageOffset())};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  // 转置是自逆映射，反向同样只是交换 stride
  auto dims = grad_output->Dims();
  auto strides = grad_output->Strides();
  const int64_t ndim = static_cast<int64_t>(dims.size());
  const int64_t d0 = NormalizeDim(dim0_, ndim);
  const int64_t d1 = NormalizeDim(dim1_, ndim);
  std::swap(dims[d0], dims[d1]);
  std::swap(strides[d0], strides[d1]);
  return {grad_output->AsStrided(dims, strides, grad_output->StorageOffset())};
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  CHECK_EQ(perm_.size(), in_dims.size())
      << "Permute: permutation size must match tensor dims";

  std::vector<int64_t> dims(in_dims.size());
  std::vector<int64_t> strides(in_strides.size());
  std::vector<bool> seen(in_dims.size(), false);
  for (size_t i = 0; i < perm_.size(); ++i) {
    const int64_t src =
        NormalizeDim(perm_[i], static_cast<int64_t>(in_dims.size()));
    CHECK(src >= 0 && src < static_cast<int64_t>(in_dims.size()))
        << "Permute: dim out of range: " << perm_[i];
    CHECK(!seen[src]) << "Permute: repeated dim in permutation";
    seen[src] = true;
    dims[i] = in_dims[src];
    strides[i] = in_strides[src];
  }
  return {input->AsStrided(dims, strides, input->StorageOffset())};
}

void Permute::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  // 反向置换 = 正向置换的逆
  std::vector<int64_t> inverse(perm_.size());
  for (size_t i = 0; i < perm_.size(); ++i) {
    inverse[NormalizeDim(perm_[i], static_cast<int64_t>(perm_.size()))] =
        static_cast<int64_t>(i);
  }
  return {std::make_shared<Permute>(inverse)->Forward({grad_output})[0]};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  CHECK_GE(sizes_.size(), in_dims.size())
      << "Expand: target ndim must be >= input ndim";

  const size_t out_ndim = sizes_.size();
  const size_t pad = out_ndim - in_dims.size();
  std::vector<int64_t> dims(out_ndim);
  std::vector<int64_t> strides(out_ndim, 0);
  for (size_t i = 0; i < out_ndim; ++i) {
    if (i < pad) {
      CHECK_GE(sizes_[i], 0);
      dims[i] = sizes_[i];
      strides[i] = 0;  // 新增前导维度：广播
      continue;
    }
    const int64_t in_dim = in_dims[i - pad];
    int64_t out_dim = sizes_[i];
    if (out_dim < 0) {
      out_dim = in_dim;  // -1 表示保持原尺寸
    }
    if (in_dim == out_dim) {
      dims[i] = out_dim;
      strides[i] = in_strides[i - pad];
    } else {
      CHECK_EQ(in_dim, 1) << "Expand: expanded dim " << i
                          << " must be 1 or equal to target size";
      CHECK_GT(out_dim, 0);
      dims[i] = out_dim;
      strides[i] = 0;  // stride 0 表示广播
    }
  }
  return {input->AsStrided(dims, strides, input->StorageOffset())};
}

void Expand::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();
  auto &dispatcher = Dispatcher::Instance();
  if (!dispatcher.HasKernel({device, "ExpandBackward"})) {
    feedback::StrideFeedback::Instance().RecordDecision(
        "ExpandBackward", "reduce broadcast axes with SumForward");
    if (grad_output->NumElements() == 0) {
      auto zero = std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                           grad_output->GetDevice());
      if (zero->NumElements() != 0) {
        zero->Fill(0.0);
      }
      return {zero};
    }
    auto grad = grad_output->ContiguousForOp("ExpandBackward");
    const auto pad = grad->Dims().size() - input_dims_.size();
    for (size_t i = 0; i < grad->Dims().size(); ++i) {
      if ((i < pad || input_dims_[i - pad] == 1) && grad->Dims()[i] != 1) {
        grad = dispatcher.Call<std::shared_ptr<Tensor>>(
            {device, "SumForward"}, grad, static_cast<int64_t>(i), true);
      }
    }
    return {std::make_shared<Tensor>(*grad, 0, input_dims_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpandBackward"}, grad_output, input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> ContiguousCopy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  if (input->IsContiguous()) {
    // 已连续：返回共享 Storage 的视图，不搬运数据
    return {input->AsStrided(input->Dims(), input->Strides(),
                             input->StorageOffset())};
  }
  return {input->CopiedContiguous("ContiguousForward", "explicit contiguous")};
}

std::vector<std::shared_ptr<Tensor>> ContiguousCopy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  // 逐元素恒等映射，梯度直接透传
  return {grad_outputs[0]};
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

namespace {
// A singleton repeat axis is used by grouped-query attention. Keep the
// general path for contiguous tensors and other shapes or providers.
bool CanRepeatRows(const Tensor &value, const std::vector<int64_t> &original,
                   int64_t repeat, int64_t axis, bool backward) {
  if (!value.GetDevice().IsPrivateUse1() || axis != 2 || repeat < 2 ||
      repeat > 16 || original.size() != 5 || original[2] != 1 ||
      value.Dims().size() != 5 || value.NumElements() == 0 ||
      value.IsContiguous() ||
      (value.Dtype() != DataType::kFLOAT32 &&
       value.Dtype() != DataType::kBFLOAT16) ||
      value.Strides()[backward ? 3 : 4] != 1) {
    return false;
  }
  if (backward) {
    const auto &dims = value.Dims();
    if (dims[2] != repeat || dims[0] != original[0] || dims[1] != original[1] ||
        dims[3] != original[3] || dims[4] != original[4]) {
      return false;
    }
  }
  return Dispatcher::Instance().HasKernel(
             {value.GetDevice().type(), "StridedRepeatRows"}) &&
         std::getenv("INFINI_TRAIN_DISABLE_STRIDED_REPEAT") == nullptr;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (CanRepeatRows(*input, input->Dims(), repeat_, dim_, false)) {
    return {Dispatcher::Instance()
                .GetKernel({device, "StridedRepeatRows"})
                .Call<std::shared_ptr<Tensor>>(input, repeat_, false)};
  }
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
  if (CanRepeatRows(*grad_output, input_dims_, repeat_, dim_, true)) {
    return {Dispatcher::Instance()
                .GetKernel({device, "StridedRepeatRows"})
                .Call<std::shared_ptr<Tensor>>(grad_output, repeat_, true)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  const int64_t ndim = static_cast<int64_t>(dims.size());
  const int64_t axis = NormalizeDim(dim_, ndim);
  CHECK(axis >= 0 && axis < ndim) << "Split: dim out of range";
  if (sizes_.empty()) {
    CHECK_GT(split_size_, 0) << "Split: split_size must be positive";
    for (int64_t left = dims[axis]; left > 0; left -= split_size_) {
      sizes_.push_back(std::min(left, split_size_));
    }
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(sizes_.size());
  std::vector<int64_t> new_dims(dims);
  const auto &strides = input->Strides();
  int64_t start = 0;
  for (int64_t length : sizes_) {
    CHECK_GT(length, 0) << "Split: sizes must be positive";
    CHECK_LE(length, dims[axis] - start) << "Split: sizes exceed dimension";
    new_dims[axis] = length;
    outputs.push_back(input->AsStrided(
        new_dims, strides, input->StorageOffset() + start * strides[axis]));
    start += length;
  }
  CHECK_EQ(start, dims[axis]) << "Split: sizes must cover dimension";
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
  CHECK_EQ(grad_outputs.size(), sizes_.size());
  const auto first = std::find_if(grad_outputs.begin(), grad_outputs.end(),
                                  [](const auto &g) { return bool(g); });
  CHECK(first != grad_outputs.end()) << "Split: missing all gradients";
  const auto device = (*first)->GetDevice();
  auto dtype = (*first)->Dtype();
  // Packed Q/K/V can have different backward compute types. Decide the
  // common type before allocating zeros for any unused pieces.
  for (const auto &grad : grad_outputs) {
    if (grad && grad->Dtype() != dtype) {
      CHECK(IsFloatingPointDType(dtype) && IsFloatingPointDType(grad->Dtype()))
          << "Split: cannot combine non-floating gradient types";
      dtype = PromoteDataTypes(dtype, grad->Dtype());
    }
  }
  const int64_t axis = NormalizeDim(dim_, input_dims_.size());
  auto grads = grad_outputs;
  auto shape = input_dims_;
  for (size_t i = 0; i < grads.size(); ++i) {
    shape[axis] = sizes_[i];
    if (!grads[i]) {
      grads[i] = std::make_shared<Tensor>(shape, dtype, device);
      grads[i]->Fill(0.0);
    } else {
      CHECK(grads[i]->Dims() == shape) << "Split: wrong gradient shape";
      CHECK(grads[i]->GetDevice() == device) << "Split: wrong gradient device";
      if (grads[i]->Dtype() != dtype) {
        grads[i] = std::make_shared<Tensor>(grads[i]->To(dtype));
      }
    }
  }
  if (grads.size() == 1) {
    return {grads[0]};
  }
  // The final axis of each Q, K and V row stays packed, even when
  // different gradients arrive in different physical head orders.
  if (device.IsPrivateUse1() && axis == 2 && input_dims_.size() == 4 &&
      grads.size() == 3 &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) &&
      std::all_of(grads.begin(), grads.end(),
                  [](const auto &g) {
                    return g->NumElements() > 0 && g->Strides().back() == 1;
                  }) &&
      std::any_of(grads.begin(), grads.end(),
                  [](const auto &g) { return !g->IsContiguous(); }) &&
      Dispatcher::Instance().HasKernel({device.type(), "StridedJoinHeads"}) &&
      std::getenv("INFINI_TRAIN_DISABLE_JOIN_HEADS") == nullptr) {
    return {Dispatcher::Instance()
                .GetKernel({device.type(), "StridedJoinHeads"})
                .Call<std::shared_ptr<Tensor>>(grads)};
  }
  // The disjoint pieces cover the parent exactly once. Concatenation needs
  // neither a full-sized zero buffer per piece nor a subsequent reduction.
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "ConcatForward"}, grads, axis)};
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
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  CHECK_EQ(starts_.size(), dims.size());
  CHECK_EQ(ends_.size(), dims.size());
  CHECK_EQ(steps_.size(), dims.size());

  // 零拷贝切片：新 stride = 原 stride * step，偏移按起点累加
  std::vector<int64_t> new_dims(dims.size());
  std::vector<int64_t> new_strides(in_strides.size());
  int64_t offset = input->StorageOffset();
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GT(steps_[i], 0) << "Slice: step must be positive";
    // Keep the clipped range for the backward scatter as well.
    const int64_t start = starts_[i] = std::max<int64_t>(0, starts_[i]);
    const int64_t end = ends_[i] = std::min<int64_t>(dims[i], ends_[i]);
    CHECK_LE(start, end) << "Slice: start > end on dim " << i;
    new_dims[i] = (end - start + steps_[i] - 1) / steps_[i];
    new_strides[i] = in_strides[i] * steps_[i];
    offset += start * in_strides[i];
  }
  return {input->AsStrided(new_dims, new_strides, offset)};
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
    auto grad = std::make_shared<Tensor>(input->Dims(), grad_output->Dtype(),
                                         grad_output->GetDevice());
    if (grad->NumElements() > 0) {
      grad->Fill(0.0);
    }
    return {grad};
  }

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
