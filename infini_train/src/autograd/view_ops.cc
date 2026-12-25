#include "infini_train/include/autograd/view_ops.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
namespace {

std::shared_ptr<Tensor> Zeros(const std::vector<int64_t> &dims, DataType dtype,
                              Device device) {
  auto t = std::make_shared<Tensor>(dims, dtype, device);
  if (t->NumElements() > 0) {
    t->Fill(0);
  }
  return t;
}

// Reshape without recording autograd history (used inside Backward).
std::shared_ptr<Tensor> ReshapeNoGraph(const std::shared_ptr<Tensor> &t,
                                       const std::vector<int64_t> &dims) {
  if (auto strides =
          layout::ComputeViewStrides(t->Dims(), t->Strides(), dims)) {
    return t->AsStridedInternal(dims, *strides, t->StorageOffset());
  }
  auto c = layout::MaterializeContiguous(t, LayoutEvent::kReshapeCopy,
                                         "ReshapeBackward");
  return c->AsStridedInternal(dims, layout::ContiguousStrides(dims),
                              c->StorageOffset());
}

std::shared_ptr<Tensor> CastTo(const std::shared_ptr<Tensor> &t,
                               DataType dtype) {
  if (t->Dtype() == dtype) {
    return t;
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {t->GetDevice().type(), "Cast"}, t, dtype);
}

}  // namespace

int DtypePromotionRank(DataType dtype) {
  switch (dtype) {
    case DataType::kFLOAT64:
      return 50;
    case DataType::kFLOAT32:
      return 40;
    case DataType::kBFLOAT16:
      return 30;
    case DataType::kFLOAT16:
      return 25;
    case DataType::kINT64:
      return 20;
    case DataType::kINT32:
      return 15;
    default:
      return 10;
  }
}

std::pair<Device, DataType> FirstGradientOptions(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto first = std::find_if(grad_outputs.begin(), grad_outputs.end(),
                                  [](const auto &g) { return g != nullptr; });
  CHECK(first != grad_outputs.end())
      << "Expected at least one defined gradient";
  const Device device = (*first)->GetDevice();
  DataType dtype = (*first)->Dtype();
  for (const auto &g : grad_outputs) {
    if (!g) {
      continue;
    }
    CHECK(g->GetDevice() == device)
        << "Multi-output backward gradients must live on the same device";
    if (DtypePromotionRank(g->Dtype()) > DtypePromotionRank(dtype)) {
      dtype = g->Dtype();
    }
  }
  return {device, dtype};
}

// ---------------------------------------------------------------- Transpose
TransposeView::TransposeView(int64_t dim0, int64_t dim1)
    : Function(kType), dim0_(dim0), dim1_(dim1) {}

std::vector<std::shared_ptr<Tensor>> TransposeView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto dims = input->Dims();
  auto strides = input->Strides();
  std::swap(dims[dim0_], dims[dim1_]);
  std::swap(strides[dim0_], strides[dim1_]);
  return {input->AsStridedInternal(dims, strides, input->StorageOffset())};
}

std::vector<std::shared_ptr<Tensor>> TransposeView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs[0];
  auto dims = grad->Dims();
  auto strides = grad->Strides();
  std::swap(dims[dim0_], dims[dim1_]);
  std::swap(strides[dim0_], strides[dim1_]);
  // Zero kernels: the gradient of a transpose is the transposed gradient view.
  return {grad->AsStridedInternal(dims, strides, grad->StorageOffset())};
}

// ------------------------------------------------------------------ Permute
PermuteView::PermuteView(std::vector<int64_t> perm)
    : Function(kType), perm_(std::move(perm)) {}

std::vector<std::shared_ptr<Tensor>> PermuteView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  std::vector<int64_t> dims(perm_.size()), strides(perm_.size());
  for (size_t i = 0; i < perm_.size(); ++i) {
    dims[i] = input->Dims()[perm_[i]];
    strides[i] = input->Strides()[perm_[i]];
  }
  return {input->AsStridedInternal(dims, strides, input->StorageOffset())};
}

std::vector<std::shared_ptr<Tensor>> PermuteView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs[0];
  std::vector<int64_t> dims(perm_.size()), strides(perm_.size());
  for (size_t i = 0; i < perm_.size(); ++i) {
    dims[perm_[i]] = grad->Dims()[i];
    strides[perm_[i]] = grad->Strides()[i];
  }
  return {grad->AsStridedInternal(dims, strides, grad->StorageOffset())};
}

// -------------------------------------------------------------------- Slice
SliceView::SliceView(std::vector<int64_t> starts, std::vector<int64_t> lengths,
                     std::vector<int64_t> steps)
    : Function(kType),
      starts_(std::move(starts)),
      lengths_(std::move(lengths)),
      steps_(std::move(steps)) {}

std::vector<std::shared_ptr<Tensor>> SliceView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const size_t rank = input->Dims().size();
  CHECK_EQ(starts_.size(), rank);
  CHECK_EQ(lengths_.size(), rank);
  CHECK_EQ(steps_.size(), rank);
  std::vector<int64_t> dims(rank), strides(rank);
  bool empty = false;
  for (size_t d = 0; d < rank; ++d) {
    dims[d] = lengths_[d];
    if (lengths_[d] == 0) {
      empty = true;
    }
    const auto new_stride = layout::CheckedMul(input->Strides()[d], steps_[d]);
    CHECK(new_stride.has_value()) << "SliceView stride overflow";
    strides[d] = *new_stride;
  }
  int64_t offset = input->StorageOffset();
  if (!empty) {
    for (size_t d = 0; d < rank; ++d) {
      const auto delta = layout::CheckedMul(starts_[d], input->Strides()[d]);
      CHECK(delta.has_value()) << "SliceView offset overflow";
      const auto next = layout::CheckedAdd(offset, *delta);
      CHECK(next.has_value()) << "SliceView offset overflow";
      offset = *next;
    }
  }
  return {input->AsStridedInternal(dims, strides, offset)};
}

void SliceView::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  if (input->GetDevice().type() == Device::DeviceType::kCPU) {
    return;
  }
  // The unmodified accelerator SliceBackward kernel only reads Dims() and
  // GetDevice() of its `input` argument. Hand it a contiguous alias of the
  // input storage instead of the (possibly strided, possibly expired) parent.
  if (input->SizeInBytes() <= input->StorageNbytes()) {
    shape_carrier_ = input->AsStridedInternal(
        input_dims_, layout::ContiguousStrides(input_dims_), 0);
  }
}

std::vector<std::shared_ptr<Tensor>> SliceView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs[0];
  const Device device = grad->GetDevice();
  const bool empty = std::any_of(lengths_.begin(), lengths_.end(),
                                 [](int64_t len) { return len == 0; });
  if (empty) {
    shape_carrier_.reset();
    return {Zeros(input_dims_, grad->Dtype(), device)};
  }

  if (device.type() == Device::DeviceType::kCPU) {
    auto grad_input = Zeros(input_dims_, grad->Dtype(), device);
    const auto base_strides = layout::ContiguousStrides(input_dims_);
    std::vector<int64_t> strides(input_dims_.size());
    int64_t offset = 0;
    for (size_t d = 0; d < input_dims_.size(); ++d) {
      const auto delta = layout::CheckedMul(starts_[d], base_strides[d]);
      CHECK(delta.has_value());
      const auto next = layout::CheckedAdd(offset, *delta);
      CHECK(next.has_value());
      offset = *next;
      const auto s = layout::CheckedMul(base_strides[d], steps_[d]);
      CHECK(s.has_value());
      strides[d] = *s;
    }
    auto region = grad_input->AsStridedInternal(lengths_, strides, offset);
    layout::StridedCopy(*region, *grad);
    return {grad_input};
  }

  std::vector<int64_t> ends(starts_.size());
  for (size_t d = 0; d < starts_.size(); ++d) {
    const auto span = layout::CheckedMul(lengths_[d] - 1, steps_[d]);
    CHECK(span.has_value());
    const auto p = layout::CheckedAdd(starts_[d], *span);
    CHECK(p.has_value());
    const auto end = layout::CheckedAdd(*p, 1);
    CHECK(end.has_value());
    ends[d] = *end;
  }
  auto carrier = shape_carrier_ ? shape_carrier_
                                : std::make_shared<Tensor>(
                                      input_dims_, grad->Dtype(), device);
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SliceBackward"}, grad, carrier, starts_, ends, steps_);
  shape_carrier_.reset();
  return {grad_input};
}

// ------------------------------------------------------------------ Reshape
ReshapeView::ReshapeView(std::vector<int64_t> dims,
                         std::vector<int64_t> strides)
    : Function(kType), dims_(std::move(dims)), strides_(std::move(strides)) {}

std::vector<std::shared_ptr<Tensor>> ReshapeView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {input->AsStridedInternal(dims_, strides_, input->StorageOffset())};
}

void ReshapeView::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> ReshapeView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {ReshapeNoGraph(grad_outputs[0], input_dims_)};
}

// ------------------------------------------------------------------- Expand
ExpandView::ExpandView(std::vector<int64_t> dims, std::vector<int64_t> strides)
    : Function(kType), dims_(std::move(dims)), strides_(std::move(strides)) {}

std::vector<std::shared_ptr<Tensor>> ExpandView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {input->AsStridedInternal(dims_, strides_, input->StorageOffset())};
}

void ExpandView::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> ExpandView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs[0];
  if (grad->NumElements() == 0) {
    return {Zeros(input_dims_, grad->Dtype(), grad->GetDevice())};
  }
  const int64_t out_rank = static_cast<int64_t>(dims_.size());
  const int64_t lead = out_rank - static_cast<int64_t>(input_dims_.size());
  std::vector<int64_t> reduce_dims;
  for (int64_t i = 0; i < out_rank; ++i) {
    if (i < lead || (input_dims_[i - lead] == 1 && dims_[i] != 1)) {
      reduce_dims.push_back(i);
    }
  }
  if (reduce_dims.empty()) {
    return {ReshapeNoGraph(grad, input_dims_)};
  }
  // Promote once, reduce every broadcast axis in FP32, cast back once: an
  // axis-by-axis BF16 reduction would round intermediate sums.
  const DataType grad_dtype = grad->Dtype();
  auto acc = CastTo(grad, DataType::kFLOAT32);
  for (auto it = reduce_dims.rbegin(); it != reduce_dims.rend(); ++it) {
    acc = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {acc->GetDevice().type(), "SumForward"}, acc, *it, true);
  }
  acc = ReshapeNoGraph(acc, input_dims_);
  return {CastTo(acc, grad_dtype)};
}

// -------------------------------------------------------------------- Split
SplitView::SplitView(std::vector<int64_t> split_sizes, int64_t dim)
    : Function(kType), split_sizes_(std::move(split_sizes)), dim_(dim) {}

std::vector<std::shared_ptr<Tensor>> SplitView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(split_sizes_.size());
  int64_t start = 0;
  for (int64_t size : split_sizes_) {
    auto dims = input->Dims();
    dims[dim_] = size;
    int64_t offset = input->StorageOffset();
    if (layout::NumElements(dims) > 0) {
      const auto delta = layout::CheckedMul(start, input->Strides()[dim_]);
      CHECK(delta.has_value()) << "SplitView: offset multiplication overflow";
      const auto next = layout::CheckedAdd(offset, *delta);
      CHECK(next.has_value()) << "SplitView: offset addition overflow";
      offset = *next;
    }
    outputs.push_back(input->AsStridedInternal(dims, input->Strides(), offset));
    start += size;
  }
  CHECK_EQ(start, input->Dims()[dim_]);
  return outputs;
}

void SplitView::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> SplitView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), split_sizes_.size());
  const auto [device, dtype] = FirstGradientOptions(grad_outputs);
  if (layout::NumElements(input_dims_) == 0) {
    return {std::make_shared<Tensor>(input_dims_, dtype, device)};
  }
  std::vector<std::shared_ptr<Tensor>> parts;
  for (size_t i = 0; i < split_sizes_.size(); ++i) {
    if (split_sizes_[i] == 0) {
      continue;  // contributes nothing to the concatenation
    }
    if (grad_outputs[i]) {
      parts.push_back(CastTo(grad_outputs[i], dtype));
    } else {
      auto dims = input_dims_;
      dims[dim_] = split_sizes_[i];
      parts.push_back(Zeros(dims, dtype, device));
    }
  }
  if (parts.empty()) {
    return {Zeros(input_dims_, dtype, device)};
  }
  if (parts.size() == 1) {
    return {ReshapeNoGraph(parts[0], input_dims_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "ConcatForward"}, parts, dim_)};
}

// ------------------------------------------------------------------- Unbind
UnbindView::UnbindView(int64_t dim) : Function(kType), dim_(dim) {}

std::vector<std::shared_ptr<Tensor>> UnbindView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto dims = input->Dims();
  auto strides = input->Strides();
  const int64_t n = dims[dim_];
  const int64_t step = strides[dim_];
  dims.erase(dims.begin() + dim_);
  strides.erase(strides.begin() + dim_);
  const int64_t piece_numel = layout::NumElements(dims);
  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(n);
  for (int64_t i = 0; i < n; ++i) {
    int64_t offset = input->StorageOffset();
    if (piece_numel > 0) {
      const auto delta = layout::CheckedMul(i, step);
      CHECK(delta.has_value()) << "UnbindView: offset multiplication overflow";
      const auto next = layout::CheckedAdd(offset, *delta);
      CHECK(next.has_value()) << "UnbindView: offset addition overflow";
      offset = *next;
    }
    outputs.push_back(input->AsStridedInternal(dims, strides, offset));
  }
  return outputs;
}

void UnbindView::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> UnbindView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto [device, dtype] = FirstGradientOptions(grad_outputs);
  if (layout::NumElements(input_dims_) == 0) {
    return {std::make_shared<Tensor>(input_dims_, dtype, device)};
  }
  auto piece_dims = input_dims_;
  piece_dims.erase(piece_dims.begin() + dim_);
  std::vector<std::shared_ptr<Tensor>> parts;
  const DataType stack_dtype = (device.IsCPU() && dtype != DataType::kFLOAT32)
                                   ? DataType::kFLOAT32
                                   : dtype;
  for (const auto &g : grad_outputs) {
    parts.push_back(g ? CastTo(g, stack_dtype)
                      : Zeros(piece_dims, stack_dtype, device));
  }
  if (parts.size() == 1) {
    auto single = ReshapeNoGraph(parts[0], input_dims_);
    return {stack_dtype == dtype ? single : CastTo(single, dtype)};
  }
  // Unbind drops the dimension, so the inverse is Stack (not Concat).
  auto stacked = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "StackForward"}, parts, dim_);
  return {stack_dtype == dtype ? stacked : CastTo(stacked, dtype)};
}

// --------------------------------------------------------------- Contiguous
ContiguousCopy::ContiguousCopy(LayoutEvent event, const char *label)
    : Function(kType), event_(event), label_(label) {}

std::vector<std::shared_ptr<Tensor>> ContiguousCopy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  // Always produce a distinct tensor object so Apply never rewrites the
  // autograd metadata of its input.
  const auto &input = input_tensors[0];
  if (input->IsContiguous()) {
    return {layout::CloneContiguous(input, /*record_feedback=*/true)};
  }
  return {layout::MaterializeContiguous(input, event_, label_, -1)};
}

std::vector<std::shared_ptr<Tensor>> ContiguousCopy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {grad_outputs[0]};
}

}  // namespace infini_train::autograd
