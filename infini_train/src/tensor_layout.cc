#include <algorithm>
#include <atomic>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/autograd/layout_view.h"
#include "infini_train/src/layout_internal.h"
#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train {
namespace {

void RecordViewCopy(const char *op, const Tensor &input, size_t bytes) {
  if (!StrideFeedback::Enabled()) return;
  const auto reason = LayoutConfig::LegacyViews()
                          ? StrideFallbackReason::kLegacyViewCopy
                          : StrideFallbackReason::kMissingLayoutKernels;
  detail::RecordStrideEvent(op, input, reason, bytes);
}

std::shared_ptr<Tensor> ApplyViewWithStrides(
    const std::shared_ptr<Tensor> &x, const std::vector<int64_t> &shape,
    const std::vector<int64_t> &strides) {
  return autograd::ApplyView(x, shape, strides, {},
                             layout::ContiguousStrides(shape));
}

std::vector<int64_t> SplitSizes(int64_t extent, int64_t size) {
  if (extent == 0) return {0};
  std::vector<int64_t> sizes(1 + (extent - 1) / size, size);
  sizes.back() = 1 + (extent - 1) % size;
  return sizes;
}

template <typename Offset>
Offset BoundedOffset(Offset offset, size_t index, size_t stride, size_t limit,
                     bool *overflow = nullptr) {
  // Saturate before multiplying. Empty layouts may have very large strides.
  if (stride && index > (limit - offset.value) / stride) {
    if (overflow) *overflow = true;
    return Offset{limit};
  }
  return Offset{offset.value + index * stride};
}

}  // namespace

std::shared_ptr<Tensor> TensorAccess::Alias(
    const Tensor &tensor, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides,
    RelativeElementOffset relative_offset) {
  return tensor.Alias(dims, strides, relative_offset.value);
}

void TensorAccess::BumpVersion(Tensor &tensor) { tensor.BumpVersion(); }

void TensorAccess::ForkVersionDomain(Tensor &view) {
  if (!view.buffer_) {
    throw std::runtime_error("Tensor has no storage");
  }
  if (!view.IsContiguous()) {
    throw std::invalid_argument("ForkVersionDomain requires contiguous view");
  }
  auto &buffer = *view.buffer_;
  std::lock_guard lock(buffer.child_versions_mutex_);
  std::erase_if(buffer.child_versions_,
                [](const auto &version) { return version.expired(); });
  auto child = std::make_shared<std::atomic<uint64_t>>(view.Version());
  buffer.child_versions_.emplace_back(child);
  view.version_ = std::move(child);
}

bool TensorAccess::StorageRangesOverlap(const Tensor &lhs, const Tensor &rhs) {
  if (&lhs == &rhs) return true;
  if (lhs.Storage() != rhs.Storage() || !lhs.NumElements() ||
      !rhs.NumElements())
    return false;
  // Strides are nonnegative, so the last logical element ends the byte span.
  struct ByteSpan {
    ByteOffset begin;
    ByteOffset end;
  };
  const auto span = [](const Tensor &t) {
    const size_t item_size = kDataTypeToSize.at(t.Dtype());
    const StorageElementOffset begin{t.StorageOffset()};
    const RelativeElementOffset last{t.ElementOffset(t.NumElements() - 1)};
    const StorageElementOffset end{begin.value + last.value + 1};
    return ByteSpan{begin.ToBytes(item_size), end.ToBytes(item_size)};
  };
  const auto lhs_span = span(lhs);
  const auto rhs_span = span(rhs);
  return lhs_span.begin < rhs_span.end && rhs_span.begin < lhs_span.end;
}

bool TensorAccess::HasUniqueStorage(const Tensor &tensor) {
  return tensor.buffer_ && tensor.buffer_.use_count() == 1;
}

std::weak_ptr<const TensorBuffer> TensorAccess::WeakStorage(
    const Tensor &tensor) {
  return tensor.buffer_;
}

std::shared_ptr<const std::atomic<uint64_t>> TensorAccess::VersionCounter(
    const Tensor &tensor) {
  return tensor.version_;
}

uint64_t TensorBuffer::Version() const { return version_->load(); }

void TensorBuffer::BumpVersion() {
  std::lock_guard lock(child_versions_mutex_);
  ++*version_;
  std::erase_if(child_versions_, [](const auto &weak) {
    auto child = weak.lock();
    if (!child) {
      return true;
    }
    ++*child;
    return false;
  });
}

uint64_t Tensor::Version() const {
  if (!buffer_) throw std::runtime_error("Tensor has no storage");
  return version_->load();
}

void Tensor::BumpVersion() {
  if (!buffer_) throw std::runtime_error("Tensor has no storage");
  if (version_ == buffer_->version_) {
    buffer_->BumpVersion();
  } else {
    ++*version_;
    ++*buffer_->version_;
  }
}

const TensorBuffer *Tensor::Storage() const { return buffer_.get(); }

size_t Tensor::StorageOffset() const {
  return byte_offset_ / kDataTypeToSize.at(dtype_);
}

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

bool Tensor::IsContiguous() const { return contiguous_; }

size_t Tensor::ElementOffset(size_t i) const {
  return contiguous_ ? i : layout::Offset(i, dims_, strides_);
}

bool Tensor::HasInternalOverlap() const {
  // Alias accepts positive strides only when each varying axis spans
  // disjoint copies of the lower-stride axes. A broadcast axis of extent
  // greater than one is therefore the only allowed source of overlap.
  if (contiguous_ || !num_elements_) return false;
  for (size_t d = 0; d < dims_.size(); ++d)
    if (dims_[d] > 1 && strides_[d] == 0) return true;
  return false;
}

std::shared_ptr<Tensor> Tensor::Alias(const std::vector<int64_t> &dims,
                                      const std::vector<int64_t> &strides,
                                      size_t relative_element_offset) const {
  if (!buffer_) throw std::runtime_error("Tensor has no storage");
  if (dims.size() != strides.size())
    throw std::invalid_argument("Stride rank mismatch");
  const auto n = layout::Numel(dims);
  const size_t item_bytes = kDataTypeToSize.at(dtype_);
  const size_t capacity = buffer_->Size() / item_bytes;
  const bool forked = version_ != buffer_->version_;
  const size_t domain_end =
      forked ? (num_elements_
                    ? StorageOffset() + ElementOffset(num_elements_ - 1) + 1
                    : StorageOffset())
             : capacity;
  // Only nonempty views address memory. Empty views must still fit the
  // byte-offset field, and cannot later spawn nonempty forked aliases.
  const size_t limit =
      n ? domain_end : std::numeric_limits<size_t>::max() / item_bytes;
  if (relative_element_offset > limit ||
      StorageOffset() > limit - relative_element_offset)
    throw std::out_of_range("Storage offset outside allocation");
  const StorageElementOffset storage_offset{StorageOffset() +
                                            relative_element_offset};
  size_t last = storage_offset.value;
  for (size_t d = 0; d < dims.size(); ++d) {
    if (strides[d] < 0)
      throw std::invalid_argument("Negative stride is not supported");
    if (n && dims[d] > 1) {
      if (static_cast<size_t>(strides[d]) >
          (domain_end - last) / (dims[d] - 1)) {
        throw std::out_of_range("View exceeds storage bounds");
      }
      last += (dims[d] - 1) * strides[d];
    }
  }
  if (n && last >= domain_end) {
    throw std::out_of_range("View exceeds storage bounds");
  }
  // Restrict internal aliases to non-overlapping positive strides plus expand.
  std::vector<std::pair<int64_t, int64_t>> axes;
  for (size_t d = 0; d < dims.size(); ++d)
    if (dims[d] > 1 && strides[d]) axes.emplace_back(strides[d], dims[d]);
  std::sort(axes.begin(), axes.end());
  size_t span = 1;
  for (auto [stride, dim] : axes) {
    if (n && static_cast<size_t>(stride) < span)
      throw std::invalid_argument("Overlapping strided view");
    if (n) span += (dim - 1) * stride;
  }
  auto out = std::make_shared<Tensor>();
  out->buffer_ = buffer_;
  out->version_ = version_;
  out->byte_offset_ = storage_offset.ToBytes(item_bytes).value;
  out->dims_ = dims;
  out->strides_ = strides;
  out->num_elements_ = n;
  out->dtype_ = dtype_;
  out->sequence_parallel_ = sequence_parallel_;
  out->is_expert_parallel_ = is_expert_parallel_;
  out->contiguous_ = layout::IsContiguousLayout(dims, strides, n);
  if (!out->IsContiguous() &&
      !Dispatcher::Instance().SupportsLayoutViews(GetDevice().type(), dtype_))
    throw std::runtime_error(
        "Backend does not support non-contiguous views for this dtype");
  return out;
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  auto shape = layout::InferShape(dims, NumElements());
  const auto strides = layout::ViewStrides(dims_, strides_, shape);
  if (!strides)
    throw std::invalid_argument("View incompatible with strides; use Reshape");
  return ApplyViewWithStrides(shared_from_this(), shape, *strides);
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  auto shape = layout::InferShape(dims, NumElements());
  if (auto strides = layout::ViewStrides(dims_, strides_, shape))
    return ApplyViewWithStrides(shared_from_this(), shape, *strides);
  return ApplyViewWithStrides(Contiguous(), shape,
                              layout::ContiguousStrides(shape));
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) return shared_from_this();
  return autograd::ApplyContiguous(shared_from_this());
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &axes) {
  if (axes.size() != dims_.size())
    throw std::invalid_argument("Permutation rank mismatch");
  const auto input_logical_strides = layout::ContiguousStrides(dims_);
  std::vector<int64_t> dims, strides, parent_logical_strides;
  std::vector<bool> seen(axes.size());
  for (auto axis : axes) {
    axis = layout::NormalizeDim(axis, axes.size());
    if (seen[axis])
      throw std::invalid_argument("Repeated permutation dimension");
    seen[axis] = true;
    dims.push_back(dims_[axis]);
    strides.push_back(strides_[axis]);
    parent_logical_strides.push_back(input_logical_strides[axis]);
  }
  if (!detail::UseLayoutViews(*this)) {
    auto result = shared_from_this();
    std::vector<int64_t> order(axes.size());
    std::iota(order.begin(), order.end(), 0);
    for (size_t i = 0; i < axes.size(); ++i) {
      const auto axis = layout::NormalizeDim(axes[i], axes.size());
      auto j = std::find(order.begin() + i, order.end(), axis) - order.begin();
      if (i != j) {
        result = result->Transpose(i, j);
        std::swap(order[i], order[j]);
      }
    }
    return result;
  }
  return autograd::ApplyView(shared_from_this(), dims, strides, {},
                             parent_logical_strides);
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  if (dims_.empty()) {
    layout::NormalizeDim(dim0, 1);
    layout::NormalizeDim(dim1, 1);
    return View({});
  }
  const auto axis0 = layout::NormalizeDim(dim0, dims_.size());
  const auto axis1 = layout::NormalizeDim(dim1, dims_.size());
  if (!detail::UseLayoutViews(*this)) {
    auto result = std::make_shared<autograd::Transpose>(axis0, axis1)
                      ->Apply({shared_from_this()})[0];
    RecordViewCopy("Transpose", *this, result->SizeInBytes());
    return result;
  }
  std::vector<int64_t> axes(dims_.size());
  std::iota(axes.begin(), axes.end(), 0);
  std::swap(axes[axis0], axes[axis1]);
  return Permute(axes);
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  if (starts.size() != dims_.size() || ends.size() != dims_.size() ||
      steps.size() != dims_.size())
    throw std::invalid_argument("Slice rank mismatch");
  auto normalized_starts = starts;
  auto normalized_ends = ends;
  for (size_t d = 0; d < dims_.size(); ++d) {
    if (steps[d] <= 0)
      throw std::invalid_argument("Slice step must be positive");
    auto &start = normalized_starts[d];
    auto &end = normalized_ends[d];
    if (start < 0) start += dims_[d];
    if (end < 0) end += dims_[d];
    start = std::clamp<int64_t>(start, 0, dims_[d]);
    end = std::clamp(end, start, dims_[d]);
  }
  if (!detail::UseLayoutViews(*this)) {
    auto result = std::make_shared<autograd::Slice>(normalized_starts,
                                                    normalized_ends, steps)
                      ->Apply({shared_from_this()})[0];
    RecordViewCopy("Slice", *this, result->SizeInBytes());
    return result;
  }
  auto dims =
      layout::SliceShape(dims_, normalized_starts, normalized_ends, steps);
  auto strides = strides_;
  auto parent_logical_strides = NumElements()
                                    ? layout::ContiguousStrides(dims_)
                                    : std::vector<int64_t>(dims_.size(), 0);
  RelativeElementOffset relative_offset;
  LogicalElementOffset parent_logical_offset;
  bool offset_overflow = false;
  constexpr auto kMaxOffset = std::numeric_limits<size_t>::max();
  constexpr auto kMaxStride = std::numeric_limits<int64_t>::max();
  for (size_t d = 0; d < dims.size(); ++d) {
    const auto start = normalized_starts[d];
    relative_offset = BoundedOffset(relative_offset, start, strides[d],
                                    kMaxOffset, &offset_overflow);
    parent_logical_offset = BoundedOffset(
        parent_logical_offset, start, parent_logical_strides[d], NumElements());
    if (strides[d] && steps[d] > kMaxStride / strides[d])
      throw std::overflow_error("Slice stride overflow");
    strides[d] *= steps[d];
    if (parent_logical_strides[d] &&
        steps[d] > kMaxStride / parent_logical_strides[d])
      throw std::overflow_error("Slice logical stride overflow");
    parent_logical_strides[d] *= steps[d];
  }
  // Preserve representable offsets even past the end. If an artificial
  // empty layout exceeds byte-offset arithmetic, retain the parent origin.
  if (!layout::Numel(dims) &&
      (offset_overflow ||
       relative_offset.value >
           kMaxOffset / kDataTypeToSize.at(dtype_) - StorageOffset()))
    relative_offset = {};
  return autograd::ApplyView(shared_from_this(), dims, strides, relative_offset,
                             parent_logical_strides, parent_logical_offset);
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  dim = layout::NormalizeDim(dim, dims_.size());
  std::vector<int64_t> starts(dims_.size(), 0), ends = dims_,
                                                steps(dims_.size(), 1);
  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  dim = layout::NormalizeDim(dim, dims_.size());
  if (start < 0) start += dims_[dim];
  if (length < 0 || start < 0 || start > dims_[dim] ||
      length > dims_[dim] - start)
    throw std::out_of_range("Narrow range outside tensor");
  return Slice(dim, start, start + length);
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &shape) {
  if (shape.size() < dims_.size())
    throw std::invalid_argument("Expand cannot remove dimensions");
  const auto pad = shape.size() - dims_.size();
  auto dims = shape;
  std::vector<int64_t> strides(shape.size(), 0), logical(shape.size(), 0);
  auto original = layout::ContiguousStrides(dims_);
  for (size_t d = shape.size(); d-- > 0;) {
    const auto old = d < pad ? 1 : dims_[d - pad];
    if (dims[d] == -1 && d >= pad) dims[d] = old;
    if (dims[d] < 0 || (old != 1 && old != dims[d]))
      throw std::invalid_argument("Invalid expand shape");
    if (d >= pad && old == dims[d]) {
      strides[d] = strides_[d - pad];
      logical[d] = original[d - pad];
    } else if (d < pad && dims[d] == 1 && !dims_.empty()) {
      if (d + 1 == shape.size())
        strides[d] = 1;
      else {
        if (strides[d + 1] &&
            dims[d + 1] > std::numeric_limits<int64_t>::max() / strides[d + 1])
          throw std::overflow_error("Expand stride overflow");
        strides[d] = dims[d + 1] * strides[d + 1];
      }
    }
  }
  if (!detail::UseLayoutViews(*this)) {
    auto result = shared_from_this();
    for (size_t i = 0; i < pad; ++i) result = result->Unsqueeze(0);
    for (size_t i = 0; i < dims.size(); ++i) {
      if (result->Dims()[i] == dims[i]) continue;
      if (dims[i]) {
        auto expanded = result->RepeatInterleave(dims[i], i);
        RecordViewCopy("Expand", *result, expanded->SizeInBytes());
        result = std::move(expanded);
      } else {
        result = result->Narrow(i, 0, 0);
      }
    }
    return result;
  }
  return autograd::ApplyView(shared_from_this(), dims, strides, {}, logical);
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(int size, int dim) {
  dim = layout::NormalizeDim(dim, dims_.size());
  if (size <= 0) throw std::invalid_argument("Split size must be positive");
  if (!detail::UseLayoutViews(*this)) {
    auto result = std::make_shared<autograd::Split>(size, dim)->Apply(
        {shared_from_this()});
    RecordViewCopy("Split", *this, SizeInBytes());
    return result;
  }
  return autograd::ApplySplit(shared_from_this(), SplitSizes(dims_[dim], size),
                              dim);
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &sizes, int64_t dim) {
  dim = layout::NormalizeDim(dim, dims_.size());
  int64_t remaining = dims_[dim];
  for (const auto size : sizes) {
    if (size < 0 || size > remaining)
      throw std::invalid_argument("Invalid split sizes");
    remaining -= size;
  }
  if (remaining)
    throw std::invalid_argument("Split sizes must cover dimension");
  if (!sizes.empty() && detail::UseLayoutViews(*this))
    return autograd::ApplySplit(shared_from_this(), sizes, dim);
  std::vector<std::shared_ptr<Tensor>> outputs;
  int64_t start = 0;
  for (const auto size : sizes) {
    outputs.push_back(Narrow(dim, start, size));
    start += size;
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks,
                                                   int64_t dim) {
  dim = layout::NormalizeDim(dim, dims_.size());
  if (chunks <= 0) throw std::invalid_argument("Chunk count must be positive");
  if (!dims_[dim]) {
    return Split(std::vector<int64_t>(chunks, 0), dim);
  }
  const auto size = 1 + (dims_[dim] - 1) / chunks;
  if (!detail::UseLayoutViews(*this)) {
    auto result = std::make_shared<autograd::Split>(size, dim)->Apply(
        {shared_from_this()});
    RecordViewCopy("Chunk", *this, SizeInBytes());
    return result;
  }
  return autograd::ApplySplit(shared_from_this(), SplitSizes(dims_[dim], size),
                              dim);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  if (dims_.empty()) {
    layout::NormalizeDim(dim, 1);
    return View({});
  }
  dim = layout::NormalizeDim(dim, dims_.size());
  auto dims = dims_, strides = strides_,
       logical = layout::ContiguousStrides(dims_);
  if (dims_[dim] == 1) {
    dims.erase(dims.begin() + dim);
    strides.erase(strides.begin() + dim);
    logical.erase(logical.begin() + dim);
  }
  return autograd::ApplyView(shared_from_this(), dims, strides, {}, logical);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  dim = layout::NormalizeDim(dim, dims_.size() + 1);
  auto dims = dims_, strides = strides_;
  int64_t inserted_stride = 1;
  if (dim < static_cast<int64_t>(dims.size())) {
    if (strides[dim] &&
        dims[dim] > std::numeric_limits<int64_t>::max() / strides[dim])
      throw std::overflow_error("Unsqueeze stride overflow");
    inserted_stride = dims[dim] * strides[dim];
  }
  dims.insert(dims.begin() + dim, 1);
  strides.insert(strides.begin() + dim, inserted_stride);
  return autograd::ApplyView(shared_from_this(), dims, strides, {},
                             layout::ContiguousStrides(dims));
}

}  // namespace infini_train
