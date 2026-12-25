#include "infini_train/include/tensor_layout.h"

#include <algorithm>
#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"

namespace infini_train::layout {
namespace {
int64_t Product(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || (a && b > INT64_MAX / a))
    throw std::invalid_argument("invalid tensor layout extent");
  return a * b;
}
int64_t Plus(int64_t a, int64_t b) {
  if (b > INT64_MAX - a)
    throw std::overflow_error("tensor layout offset overflow");
  return a + b;
}
bool EnvEnabled(const char *name) {
  const char *value = std::getenv(name);
  return value && std::string_view(value) == "1";
}
template <class T>
std::string Describe(const T &values) {
  std::string out = "[";
  for (auto value : values) {
    if (out.size() > 1) out += ",";
    out += std::to_string(value);
  }
  return out + "]";
}
}  // namespace

bool LegacyViews() {
  static const bool enabled = EnvEnabled("INFINITRAIN_LEGACY_VIEWS");
  return enabled;
}
void Report(std::string_view operation, const Tensor &input,
            std::string_view action) {
  static const bool enabled = EnvEnabled("INFINITRAIN_LAYOUT_FEEDBACK");
  if (enabled)
    LOG(INFO) << "layout op=" << operation << " action=" << action
              << " dims=" << Describe(input.Dims())
              << " strides=" << Describe(input.Strides())
              << " offset=" << input.StorageOffset();
}
int64_t Numel(const Shape &sizes) {
  bool empty = false;
  for (auto size : sizes) {
    if (size < 0) throw std::invalid_argument("negative tensor dimension");
    empty |= size == 0;
  }
  if (empty) return 0;
  int64_t result = 1;
  for (auto size : sizes) result = Product(result, size);
  return result;
}
Shape DenseStrides(const Shape &sizes) {
  Shape strides(sizes.size());
  int64_t stride = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    strides[i] = stride;
    stride = Product(stride, std::max<int64_t>(sizes[i], 1));
  }
  return strides;
}
bool IsContiguous(const Shape &sizes, const Shape &strides) {
  if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) return true;
  int64_t next = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    if (sizes[i] != 1 && strides[i] != next) return false;
    next *= sizes[i];
  }
  return true;
}
Shape InferShape(Shape sizes, int64_t numel) {
  auto unknown = std::find(sizes.begin(), sizes.end(), -1);
  if (unknown != sizes.end()) {
    *unknown = 1;
    int64_t known = Numel(sizes);
    if (!known || numel % known)
      throw std::invalid_argument("ambiguous inferred size");
    *unknown = numel / known;
  }
  if (Numel(sizes) != numel)
    throw std::invalid_argument("reshape changes element count");
  return sizes;
}
size_t CheckedByteOffset(size_t base_bytes, size_t offset, size_t unit_bytes) {
  if (!unit_bytes || offset > (SIZE_MAX - base_bytes) / unit_bytes)
    throw std::out_of_range("tensor storage offset overflow");
  return base_bytes + offset * unit_bytes;
}

size_t CheckedByteSize(size_t elements, size_t item_size) {
  if (!item_size || elements > SIZE_MAX / item_size)
    throw std::overflow_error("tensor byte count overflow");
  return elements * item_size;
}

size_t CheckBounds(const Shape &sizes, const Shape &strides, size_t byte_offset,
                   size_t item_size, size_t storage_bytes) {
  if (!item_size || sizes.size() != strides.size() || byte_offset % item_size ||
      byte_offset > storage_bytes)
    throw std::out_of_range("invalid storage offset or tensor rank");
  if (std::any_of(strides.begin(), strides.end(), [](auto s) { return s < 0; }))
    throw std::invalid_argument("negative strides are unsupported");
  const size_t elements = Numel(sizes);
  if (!elements) return 0;
  // A zero-stride view can address a single element yet be too large to
  // represent the logical byte count returned by SizeInBytes().
  CheckedByteSize(elements, item_size);
  int64_t last = 0;
  for (size_t i = 0; i < sizes.size(); ++i)
    last = Plus(last, Product(sizes[i] - 1, strides[i]));
  if (static_cast<size_t>(last) >= (storage_bytes - byte_offset) / item_size)
    throw std::out_of_range("tensor view exceeds storage");
  return elements;
}
std::shared_ptr<Tensor> Reshape(const Tensor &input, const Shape &sizes,
                                bool allow_copy) {
  if (sizes == input.Dims()) return input.Alias(sizes, input.Strides());
  if (input.IsContiguous()) return input.Alias(sizes, DenseStrides(sizes));
  // Collapse only runs of physical dimensions with uninterrupted logical order.
  // Target dimensions may split a run, but may not bridge a gap between runs.
  const auto &old = input.Dims();
  const auto &step = input.Strides();
  Shape strides(sizes.size());
  int dst = static_cast<int>(sizes.size()) - 1;
  int64_t base = step.back(), volume = 1;
  for (int i = static_cast<int>(old.size()) - 1; i >= 0; --i) {
    volume *= old[i];
    if (i && (old[i - 1] == 1 || step[i - 1] == Product(volume, base)))
      continue;
    int64_t used = 1;
    while (dst >= 0 && (used < volume || sizes[dst] == 1)) {
      strides[dst] = Product(used, base);
      used *= sizes[dst--];
    }
    if (used != volume) {
      if (!allow_copy)
        throw std::invalid_argument(
            "View cannot merge non-contiguous dimensions");
      Report("Reshape", input, "copy: incompatible strides");
      return input.DenseCopy()->Alias(sizes, DenseStrides(sizes));
    }
    if (i) base = step[i - 1];
    volume = 1;
  }
  return input.Alias(sizes, strides);
}

int64_t Axis(int64_t dim, size_t rank) {
  if (dim < 0) dim += static_cast<int64_t>(rank);
  if (dim < 0 || static_cast<size_t>(dim) >= rank)
    throw std::out_of_range("tensor axis");
  return dim;
}
std::shared_ptr<Tensor> Transpose(const Tensor &t, int64_t a, int64_t b) {
  auto sizes = t.Dims(), strides = t.Strides();
  a = Axis(a, sizes.size());
  b = Axis(b, sizes.size());
  std::swap(sizes[a], sizes[b]);
  std::swap(strides[a], strides[b]);
  return t.Alias(sizes, strides);
}
std::shared_ptr<Tensor> Slice(const Tensor &t, const Shape &starts,
                              const Shape &ends, const Shape &steps) {
  auto sizes = t.Dims(), strides = t.Strides();
  if (starts.size() != sizes.size() || ends.size() != sizes.size() ||
      steps.size() != sizes.size())
    throw std::invalid_argument("slice rank mismatch");
  int64_t offset = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (steps[i] <= 0)
      throw std::invalid_argument("slice step must be positive");
    auto clamp = [&](int64_t v) {
      return std::clamp(v < 0 ? v + sizes[i] : v, int64_t{0}, sizes[i]);
    };
    auto start = clamp(starts[i]), end = clamp(ends[i]);
    sizes[i] = end <= start ? 0 : 1 + (end - start - 1) / steps[i];
    offset = Plus(offset, Product(start, strides[i]));
    strides[i] = Product(strides[i], steps[i]);
  }
  // Preserve the start of an empty slice. A stepped parent can put its
  // logical end beyond the allocation. Keep DataPtr() at most one past it.
  if (!Numel(sizes)) {
    const size_t available = t.StorageSize() - t.StorageOffset();
    return t.Alias(sizes, strides, std::min<size_t>(offset, available));
  }
  return t.Alias(sizes, strides, offset);
}

}  // namespace infini_train::layout

namespace infini_train {
const std::vector<int64_t> &Tensor::Strides() const { return strides_; }
size_t Tensor::StorageOffset() const {
  return offset_ / kDataTypeToSize.at(dtype_);
}
size_t Tensor::StorageSize() const {
  return buffer_->Size() / kDataTypeToSize.at(dtype_);
}
bool Tensor::SharesStorage(const Tensor &other) const {
  return buffer_ == other.buffer_;
}
std::shared_ptr<Tensor> Tensor::Alias(const std::vector<int64_t> &sizes,
                                      const std::vector<int64_t> &strides,
                                      size_t element_offset) const {
  auto width = kDataTypeToSize.at(dtype_);
  const auto bytes = layout::CheckedByteOffset(offset_, element_offset, width);
  const auto elements =
      layout::CheckBounds(sizes, strides, bytes, width, buffer_->Size());
  auto view = std::make_shared<Tensor>();
  view->buffer_ = buffer_;
  view->offset_ = bytes;
  view->dims_ = sizes;
  view->strides_ = strides;
  view->contiguous_ = layout::IsContiguous(sizes, strides);
  view->num_elements_ = elements;
  view->dtype_ = dtype_;
  view->sequence_parallel_ = sequence_parallel_;
  view->is_expert_parallel_ = is_expert_parallel_;
  return view;
}
}  // namespace infini_train
