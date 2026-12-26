#include "infini_train/src/autograd/layout_view.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_blas.h"
#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train::autograd {
namespace {

// View backward needs a mapping to the same parent, not the parent's values.
// Neither the intermediate Tensor nor its allocation should be kept alive.
class ViewParentBinding {
 public:
  void Save(const std::shared_ptr<Tensor> &parent) {
    if (!parent->requires_grad()) return;
    parent_ = parent;
    storage_ = TensorAccess::WeakStorage(*parent);
    version_counter_ = TensorAccess::VersionCounter(*parent);
    offset_ = StorageElementOffset{parent->StorageOffset()};
  }

  void Check() const {
    if (const auto parent = parent_.lock()) {
      const auto storage = storage_.lock();
      if (!storage || parent->Storage() != storage.get() ||
          TensorAccess::VersionCounter(*parent) != version_counter_ ||
          StorageElementOffset{parent->StorageOffset()} != offset_)
        throw std::runtime_error("View parent binding changed before backward");
    }
  }

 private:
  std::weak_ptr<Tensor> parent_;
  std::weak_ptr<const TensorBuffer> storage_;
  std::shared_ptr<const std::atomic<uint64_t>> version_counter_;
  StorageElementOffset offset_;
};

// Forward uses element offsets in storage relative to the parent data pointer.
// Backward maps into the immediate parent's logical (contiguous) coordinates.
class LayoutView final : public Function {
 public:
  LayoutView(std::vector<int64_t> dims, std::vector<int64_t> strides,
             RelativeElementOffset relative_offset,
             std::vector<int64_t> parent_logical_strides,
             LogicalElementOffset parent_logical_offset, bool copy = false);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  ViewParentBinding parent_;
  std::vector<int64_t> dims_, strides_, parent_logical_strides_, input_dims_;
  RelativeElementOffset relative_offset_;
  LogicalElementOffset parent_logical_offset_;
  bool copy_;
};

LayoutView::LayoutView(std::vector<int64_t> dims, std::vector<int64_t> strides,
                       RelativeElementOffset relative_offset,
                       std::vector<int64_t> parent_logical_strides,
                       LogicalElementOffset parent_logical_offset, bool copy)
    : Function("LayoutView"),
      dims_(std::move(dims)),
      strides_(std::move(strides)),
      parent_logical_strides_(std::move(parent_logical_strides)),
      relative_offset_(relative_offset),
      parent_logical_offset_(parent_logical_offset),
      copy_(copy) {}

std::vector<std::shared_ptr<Tensor>> LayoutView::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &x = inputs[0];
  parent_.Save(x);
  input_dims_ = x->Dims();
  if (copy_) {
    auto out = std::make_shared<Tensor>(x->Dims(), x->Dtype(), x->GetDevice());
    out->CopyFrom(*x);
    detail::RecordStrideEvent("Contiguous", *x,
                              StrideFallbackReason::kRequestedContiguous,
                              x->SizeInBytes());
    return {out};
  }
  return {TensorAccess::Alias(*x, dims_, strides_, relative_offset_)};
}

bool ZeroIfNoStridedFill(Tensor &out);

std::vector<std::shared_ptr<Tensor>> LayoutView::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  parent_.Check();
  const auto &g = grads[0];
  core::DeviceGuard guard(g->GetDevice());
  // Each node maps to its immediate parent. Earlier Slice/Permute nodes
  // apply their own scatter after the reduction of an Expand node.
  for (size_t axis = 0; axis < dims_.size(); ++axis) {
    if (parent_logical_strides_[axis] == 0 && dims_[axis] > 1 &&
        g->NumElements()) {
#ifndef USE_CUDA
      if (g->GetDevice().IsPrivateUse1()) {
        return {kernels::common::ReduceExpandedGradient(g, input_dims_)};
      }
#endif
      return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {g->GetDevice().type(), "ExpandBackward"}, g, input_dims_)};
    }
  }
  if (g->NumElements() == layout::Numel(input_dims_) &&
      parent_logical_offset_ == LogicalElementOffset{} &&
      layout::IsContiguousLayout(dims_, parent_logical_strides_,
                                 g->NumElements())) {
    if (auto strides =
            layout::ViewStrides(g->Dims(), g->Strides(), input_dims_))
      return {TensorAccess::Alias(*g, input_dims_, *strides)};
  }
  // A pure permutation is bijective. Undo it in the gradient metadata even
  // when the upstream gradient is itself sliced or broadcast.
  if (parent_logical_offset_ == LogicalElementOffset{} && g->NumElements() &&
      dims_.size() == input_dims_.size() &&
      g->NumElements() == layout::Numel(input_dims_)) {
    const auto logical = layout::ContiguousStrides(input_dims_);
    auto inverse = logical;
    bool permutation = true;
    for (size_t i = 0; i < dims_.size(); ++i) {
      if (dims_[i] <= 1) continue;
      auto axis = input_dims_.size();
      for (size_t j = 0; j < input_dims_.size(); ++j)
        if (logical[j] == parent_logical_strides_[i] &&
            input_dims_[j] == dims_[i]) {
          axis = j;
          break;
        }
      if (axis == input_dims_.size()) {
        permutation = false;
        break;
      }
      inverse[axis] = g->Strides()[i];
    }
    if (permutation) return {TensorAccess::Alias(*g, input_dims_, inverse)};
  }
#ifndef USE_CUDA
  if (g->GetDevice().IsPrivateUse1() && g->NumElements() &&
      g->Dtype() != DataType::kBOOL && dims_.size() == input_dims_.size() &&
      g->Dims() == dims_) {
    const auto &dispatcher = Dispatcher::Instance();
    const Dispatcher::LookupKey copy_key{g->GetDevice().type(), "StridedCopy"};
    const Dispatcher::LookupKey slice_bw_key{g->GetDevice().type(),
                                             "SliceBackward"};
    if (!dispatcher.HasKernel(copy_key) && dispatcher.HasKernel(slice_bw_key) &&
        dispatcher.GetKernel(slice_bw_key)
            .Capabilities()
            .SupportsDtype(g->Dtype())) {
      size_t block_elems = 1;
      for (size_t i = dims_.size(); i-- > 0;) {
        if (dims_[i] == 1) continue;
        if (parent_logical_strides_[i] != static_cast<int64_t>(block_elems) ||
            g->Strides()[i] != static_cast<int64_t>(block_elems)) {
          break;
        }
        block_elems *= static_cast<size_t>(dims_[i]);
      }
      const size_t parent_numel = layout::Numel(input_dims_);
      if (g->NumElements() / block_elems > 64 &&
          parent_logical_offset_.value < parent_numel) {
        const auto contiguous_strides = layout::ContiguousStrides(input_dims_);
        std::vector<int64_t> starts(dims_.size(), 0);
        std::vector<int64_t> ends(dims_.size(), 0);
        std::vector<int64_t> steps(dims_.size(), 1);
        size_t rem = parent_logical_offset_.value;
        bool valid_slice = true;
        for (size_t i = 0; i < dims_.size(); ++i) {
          if (input_dims_[i] <= 0 || dims_[i] <= 0 ||
              contiguous_strides[i] <= 0) {
            valid_slice = false;
            break;
          }
          const size_t c_stride = static_cast<size_t>(contiguous_strides[i]);
          starts[i] = static_cast<int64_t>(rem / c_stride);
          rem %= c_stride;
          if (starts[i] >= input_dims_[i]) {
            valid_slice = false;
            break;
          }
          if (dims_[i] == 1) {
            steps[i] = 1;
            ends[i] = starts[i] + 1;
          } else {
            if (parent_logical_strides_[i] <= 0 ||
                parent_logical_strides_[i] % contiguous_strides[i] != 0) {
              valid_slice = false;
              break;
            }
            steps[i] = parent_logical_strides_[i] / contiguous_strides[i];
            int64_t span = 0;
            if (steps[i] <= 0 ||
                __builtin_mul_overflow(dims_[i] - 1, steps[i], &span) ||
                span >= input_dims_[i] - starts[i]) {
              valid_slice = false;
              break;
            }
            ends[i] = starts[i] + span + 1;
          }
        }
        if (valid_slice && rem == 0) {
          autograd::NoGradGuard no_grad;
          auto g_dense = g->IsContiguous() ? g : g->Contiguous();
          auto shape_carrier =
              std::make_shared<Tensor>(input_dims_, g->Dtype(), g->GetDevice());
          return {dispatcher.Call<std::shared_ptr<Tensor>>(
              slice_bw_key, g_dense, shape_carrier, starts, ends, steps)};
        }
      }
    }
  }
#endif
  auto out = std::make_shared<Tensor>(input_dims_, g->Dtype(), g->GetDevice());
  if (out->NumElements() != g->NumElements() && !ZeroIfNoStridedFill(*out)) {
    out->Fill(0.0f);
  }
  if (g->NumElements())
    TensorAccess::Alias(*out, dims_, parent_logical_strides_,
                        parent_logical_offset_.FromDenseOrigin())
        ->CopyFrom(*g);
  return {out};
}

// Return true when the whole gradient was cleared, so missing shards can be
// skipped. A strided Fill can instead clear just the missing regions.
bool ZeroIfNoStridedFill(Tensor &out) {
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey key{out.GetDevice().type(), "Fill"};
  if (dispatcher.HasKernel(key)) {
    const auto &caps = dispatcher.GetKernel(key).Capabilities();
    if (caps.SupportsDtype(out.Dtype())) {
      if (caps.SupportsStridedArgument(0) && caps.MutatesArgument(0))
        return false;
      out.Fill(0.0f);
      return true;
    }
  }
  Tensor zeros(out.Dims(), out.Dtype(), Device());
  std::memset(zeros.DataPtr(), 0, zeros.SizeInBytes());
  out.CopyFrom(zeros);
  return true;
}

// Disjoint outputs share a single autograd edge and a single allocation
// for the parent gradient.
class LayoutSplit final : public Function {
 public:
  LayoutSplit(std::vector<int64_t> sizes, int64_t dim)
      : Function("LayoutSplit"), sizes_(std::move(sizes)), dim_(dim) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  ViewParentBinding parent_;
  std::vector<int64_t> sizes_, input_dims_;
  int64_t dim_;
};

std::vector<std::shared_ptr<Tensor>> LayoutSplit::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &x = inputs[0];
  parent_.Save(x);
  input_dims_ = x->Dims();
  std::vector<std::shared_ptr<Tensor>> result;
  result.reserve(sizes_.size());
  const auto &strides = x->Strides();
  auto slice_dims = input_dims_;
  constexpr auto kMaxOffset = std::numeric_limits<size_t>::max();
  size_t start = 0;
  for (const auto size : sizes_) {
    slice_dims[dim_] = size;
    RelativeElementOffset relative_offset;
    const bool offset_overflow =
        __builtin_mul_overflow(start, strides[dim_], &relative_offset.value);
    if (offset_overflow) relative_offset = RelativeElementOffset{kMaxOffset};
    // Match Slice for empty views whose logical offset cannot fit in bytes.
    if (!layout::Numel(slice_dims) &&
        (offset_overflow ||
         relative_offset.value >
             kMaxOffset / kDataTypeToSize.at(x->Dtype()) - x->StorageOffset()))
      relative_offset = {};
    result.push_back(
        TensorAccess::Alias(*x, slice_dims, strides, relative_offset));
    start += size;
  }
  return result;
}

std::vector<std::shared_ptr<Tensor>> LayoutSplit::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  parent_.Check();
  const auto used = std::find_if(grads.begin(), grads.end(),
                                 [](const auto &g) { return g != nullptr; });
  CHECK(used != grads.end());
  const auto device = (*used)->GetDevice();
  core::DeviceGuard guard(device);
  auto dtype = (*used)->Dtype();
  for (const auto &grad : grads)
    if (grad) dtype = PromoteDataTypes(dtype, grad->Dtype());
  if (std::find(input_dims_.begin(), input_dims_.end(), 0) !=
      input_dims_.end()) {
    return {std::make_shared<Tensor>(input_dims_, dtype, device)};
  }
  const Dispatcher::LookupKey concat{device.type(), "ConcatForward"};
  if (grads.size() <= 3 && Dispatcher::Instance().HasKernel(concat)) {
    const auto &kernel = Dispatcher::Instance().GetKernel(concat);
    const auto &caps = kernel.Capabilities();
    const bool strided = caps.SupportsStridedArgument(0) &&
                         caps.ArgumentMutability(0) == ArgMutability::kReadOnly;
    // A backend may support layout views before adapting its concat kernel.
    // Copy straight into the output regions if concat would need packing.
    if (caps.SupportsDtype(dtype) &&
        std::all_of(grads.begin(), grads.end(), [&](const auto &g) {
          return g && g->Dtype() == dtype && (strided || g->IsContiguous());
        })) {
      return {kernel.Call<std::shared_ptr<Tensor>>(grads, dim_)};
    }
  }
#ifndef USE_CUDA
  if (device.IsPrivateUse1() && dtype != DataType::kBOOL &&
      !Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"}) &&
      Dispatcher::Instance().HasKernel(concat) &&
      Dispatcher::Instance().GetKernel(concat).Capabilities().SupportsDtype(
          dtype)) {
    const bool can_zero_missing =
        std::all_of(grads.begin(), grads.end(),
                    [](const auto &g) { return g != nullptr; }) ||
        (Dispatcher::Instance().HasKernel({device.type(), "Fill"}) &&
         Dispatcher::Instance()
             .GetKernel({device.type(), "Fill"})
             .Capabilities()
             .SupportsDtype(dtype));
    if (can_zero_missing) {
      autograd::NoGradGuard no_grad;
      std::vector<std::shared_ptr<Tensor>> shards;
      shards.reserve(sizes_.size());
      for (size_t i = 0; i < sizes_.size(); ++i) {
        if (sizes_[i] == 0) continue;
        if (grads[i]) {
          auto shard = grads[i];
          if (!shard->IsContiguous()) shard = shard->Contiguous();
          if (shard->Dtype() != dtype) {
            shard = std::make_shared<Tensor>(shard->To(dtype));
          }
          shards.push_back(std::move(shard));
        } else {
          auto region_dims = input_dims_;
          region_dims[dim_] = sizes_[i];
          auto zero_shard =
              std::make_shared<Tensor>(region_dims, dtype, device);
          zero_shard->Fill(0.0f);
          shards.push_back(std::move(zero_shard));
        }
      }
      if (shards.size() == 1) return {shards[0]};
      if (!shards.empty()) {
        return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            concat, shards, dim_)};
      }
    }
  }
#endif
  auto out = std::make_shared<Tensor>(input_dims_, dtype, device);
  bool zeroed = false;
  for (size_t i = 0; i < sizes_.size(); ++i) {
    if (sizes_[i] > 0 && !grads[i]) {
      zeroed = ZeroIfNoStridedFill(*out);
      break;
    }
  }
  const auto &out_strides = out->Strides();
  int64_t start = 0;
  for (size_t i = 0; i < sizes_.size(); ++i) {
    const RelativeElementOffset relative_offset{
        static_cast<size_t>(start) * static_cast<size_t>(out_strides[dim_])};
    start += sizes_[i];
    if (sizes_[i] == 0 || (zeroed && !grads[i])) continue;
    auto region_dims = input_dims_;
    region_dims[dim_] = sizes_[i];
    // Narrow may copy if legacy views were enabled after forward.
    auto region =
        TensorAccess::Alias(*out, region_dims, out_strides, relative_offset);
    if (grads[i]) {
      if (grads[i]->Dtype() == dtype)
        region->CopyFrom(*grads[i]);
      else
        region->CopyFrom(grads[i]->To(dtype));
    } else {
      region->Fill(0.0f);
    }
  }
  return {out};
}

}  // namespace

std::shared_ptr<Tensor> ApplyView(
    const std::shared_ptr<Tensor> &x, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides, RelativeElementOffset relative_offset,
    const std::vector<int64_t> &parent_logical_strides) {
  return ApplyView(x, dims, strides, relative_offset, parent_logical_strides,
                   LogicalElementOffset{});
}

std::shared_ptr<Tensor> ApplyView(
    const std::shared_ptr<Tensor> &x, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides, RelativeElementOffset relative_offset,
    const std::vector<int64_t> &parent_logical_strides,
    LogicalElementOffset parent_logical_offset) {
  return std::make_shared<LayoutView>(dims, strides, relative_offset,
                                      parent_logical_strides,
                                      parent_logical_offset)
      ->Apply({x})[0];
}

std::shared_ptr<Tensor> ApplyContiguous(const std::shared_ptr<Tensor> &x) {
  auto strides = layout::ContiguousStrides(x->Dims());
  return std::make_shared<LayoutView>(x->Dims(), strides,
                                      RelativeElementOffset{}, strides,
                                      LogicalElementOffset{}, true)
      ->Apply({x})[0];
}

std::vector<std::shared_ptr<Tensor>> ApplySplit(
    const std::shared_ptr<Tensor> &x, std::vector<int64_t> sizes, int64_t dim) {
  return std::make_shared<LayoutSplit>(std::move(sizes), dim)->Apply({x});
}

}  // namespace infini_train::autograd
