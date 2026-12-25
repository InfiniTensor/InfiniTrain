#include "infini_train/include/tensor_layout.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace infini_train {
namespace {

// Keep arithmetic representable by the signed indices used in backend kernels.
constexpr size_t kMaxIndex = std::numeric_limits<int64_t>::max();

size_t CheckedMultiply(size_t lhs, size_t rhs) {
  if (rhs != 0 && lhs > kMaxIndex / rhs) {
    throw std::overflow_error("Tensor layout multiplication overflows int64");
  }
  return lhs * rhs;
}

size_t CheckedAdd(size_t lhs, size_t rhs) {
  if (lhs > kMaxIndex || rhs > kMaxIndex - lhs) {
    throw std::overflow_error("Tensor layout addition overflows int64");
  }
  return lhs + rhs;
}

std::vector<int64_t> DenseStrides(const std::vector<int64_t> &sizes) {
  std::vector<int64_t> strides(sizes.size());
  size_t stride = 1;
  for (size_t i = sizes.size(); i > 0; --i) {
    if (sizes[i - 1] < 0) {
      throw std::invalid_argument("Tensor sizes must be nonnegative");
    }
    strides[i - 1] = stride;
    stride = CheckedMultiply(stride, std::max<int64_t>(sizes[i - 1], 1));
  }
  return strides;
}

}  // namespace

TensorLayout::TensorLayout(const std::vector<int64_t> &sizes)
    : TensorLayout(sizes, DenseStrides(sizes), 0) {}

TensorLayout::TensorLayout(const std::vector<int64_t> &sizes,
                           const std::vector<int64_t> &strides,
                           size_t storage_offset)
    : sizes_(sizes), strides_(strides), storage_offset_(storage_offset) {
  if (sizes.size() != strides.size()) {
    throw std::invalid_argument(
        "Tensor sizes and strides must have equal rank");
  }
  bool empty = false;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] < 0 || strides[i] < 0) {
      throw std::invalid_argument("Negative sizes or strides are unsupported");
    }
    empty = empty || sizes[i] == 0;
  }
  required_storage_elements_ = CheckedAdd(storage_offset, 0);
  num_elements_ = empty ? 0 : 1;
  if (empty) {
    return;
  }
  for (size_t i = 0; i < sizes.size(); ++i) {
    num_elements_ = CheckedMultiply(num_elements_, sizes[i]);
    required_storage_elements_ = CheckedAdd(
        required_storage_elements_, CheckedMultiply(sizes[i] - 1, strides[i]));
  }
  required_storage_elements_ = CheckedAdd(required_storage_elements_, 1);
}

const std::vector<int64_t> &TensorLayout::Sizes() const { return sizes_; }

const std::vector<int64_t> &TensorLayout::Strides() const { return strides_; }

size_t TensorLayout::NumElements() const { return num_elements_; }

size_t TensorLayout::StorageOffset() const { return storage_offset_; }

size_t TensorLayout::RequiredStorageElements() const {
  return required_storage_elements_;
}

bool TensorLayout::IsContiguous() const {
  if (num_elements_ == 0) {
    return true;
  }
  size_t expected_stride = 1;
  for (size_t i = sizes_.size(); i > 0; --i) {
    if (sizes_[i - 1] != 1) {
      if (strides_[i - 1] != expected_stride) {
        return false;
      }
      expected_stride *= sizes_[i - 1];
    }
  }
  return true;
}

size_t TensorLayout::StorageIndex(size_t logical_index) const {
  if (logical_index >= num_elements_) {
    throw std::out_of_range("Tensor logical index is outside its shape");
  }
  size_t result = storage_offset_;
  for (size_t i = sizes_.size(); i > 0; --i) {
    result += (logical_index % sizes_[i - 1]) * strides_[i - 1];
    logical_index /= sizes_[i - 1];
  }
  return result;
}

bool TensorLayout::IsNonOverlapping() const {
  if (num_elements_ <= 1) return true;
  std::vector<size_t> order(sizes_.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return strides_[a] < strides_[b]; });
  size_t span = 1;
  for (auto dim : order) {
    if (sizes_[dim] <= 1) continue;
    if (strides_[dim] < span) return false;
    span += (sizes_[dim] - 1) * strides_[dim];
  }
  return true;
}

TensorLayout TensorLayout::Transpose(int64_t dim0, int64_t dim1) const {
  const int64_t rank = sizes_.size();
  if (dim0 < 0) dim0 += rank;
  if (dim1 < 0) dim1 += rank;
  if (dim0 < 0 || dim0 >= rank || dim1 < 0 || dim1 >= rank)
    throw std::out_of_range("Transpose dimension outside tensor rank");
  auto sizes = sizes_;
  auto strides = strides_;
  std::swap(sizes[dim0], sizes[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return TensorLayout(sizes, strides, storage_offset_);
}

TensorLayout TensorLayout::Slice(const std::vector<int64_t> &starts,
                                 const std::vector<int64_t> &ends,
                                 const std::vector<int64_t> &steps) const {
  if (starts.size() != sizes_.size() || ends.size() != sizes_.size() ||
      steps.size() != sizes_.size())
    throw std::invalid_argument("Slice vectors must match tensor rank");
  auto sizes = sizes_;
  auto strides = strides_;
  size_t offset = storage_offset_;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (steps[i] <= 0)
      throw std::invalid_argument("Slice step must be positive");
    auto normalize = [&](int64_t value) {
      if (value < 0) value += sizes_[i];
      return std::clamp<int64_t>(value, 0, sizes_[i]);
    };
    const auto start = normalize(starts[i]);
    const auto end = normalize(ends[i]);
    const auto length = std::max<int64_t>(end - start, 0);
    sizes[i] = length / steps[i] + (length % steps[i] != 0);
    offset = CheckedAdd(offset, CheckedMultiply(start, strides_[i]));
    strides[i] = CheckedMultiply(strides_[i], steps[i]);
  }
  return TensorLayout(sizes, strides, offset);
}

TensorLayout TensorLayout::View(const std::vector<int64_t> &requested) const {
  auto sizes = requested;
  int64_t inferred = -1;
  size_t count = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == -1) {
      if (inferred != -1)
        throw std::invalid_argument("Only one inferred dimension is allowed");
      inferred = i;
    } else {
      if (sizes[i] < 0) throw std::invalid_argument("Invalid View dimension");
      count = CheckedMultiply(count, sizes[i]);
    }
  }
  if (inferred != -1) {
    if (count == 0 || num_elements_ % count != 0)
      throw std::invalid_argument("Cannot infer View dimension");
    sizes[inferred] = num_elements_ / count;
  } else if (count != num_elements_) {
    throw std::invalid_argument("View must preserve element count");
  }
  if (sizes == sizes_) return TensorLayout(sizes, strides_, storage_offset_);
  if (num_elements_ == 0 || sizes_.empty()) {
    const TensorLayout dense(sizes);
    return TensorLayout(sizes, dense.Strides(), storage_offset_);
  }
  std::vector<int64_t> strides(sizes.size());
  int64_t next = static_cast<int64_t>(sizes.size()) - 1;
  size_t chunk_size = 1;
  size_t new_size = 1;
  size_t base_stride = strides_.back();
  for (int64_t dim = static_cast<int64_t>(sizes_.size()) - 1; dim >= 0; --dim) {
    chunk_size *= sizes_[dim];
    const bool boundary =
        dim == 0 ||
        (sizes_[dim - 1] != 1 &&
         (base_stride == 0 ? strides_[dim - 1] != 0
                           : (strides_[dim - 1] / base_stride != chunk_size ||
                              strides_[dim - 1] % base_stride != 0)));
    if (!boundary) continue;
    while (next >= 0 && (new_size < chunk_size || sizes[next] == 1)) {
      strides[next] = CheckedMultiply(new_size, base_stride);
      new_size *= sizes[next--];
    }
    if (new_size != chunk_size)
      throw std::invalid_argument(
          "View layout is incompatible; use Reshape to allow a copy");
    if (dim > 0) {
      base_stride = strides_[dim - 1];
      chunk_size = new_size = 1;
    }
  }
  if (next != -1) throw std::invalid_argument("View layout is incompatible");
  return TensorLayout(sizes, strides, storage_offset_);
}

TensorLayout TensorLayout::Expand(const std::vector<int64_t> &requested) const {
  if (requested.size() < sizes_.size())
    throw std::invalid_argument("Expand cannot remove dimensions");
  auto sizes = requested;
  std::vector<int64_t> strides(sizes.size(), 0);
  const size_t padding = sizes.size() - sizes_.size();
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (i < padding) {
      if (sizes[i] < 0)
        throw std::invalid_argument(
            "New Expand dimensions must be nonnegative");
      continue;
    }
    const size_t source = i - padding;
    if (sizes[i] == -1) sizes[i] = sizes_[source];
    if (sizes[i] < 0 || (sizes[i] != sizes_[source] && sizes_[source] != 1))
      throw std::invalid_argument(
          "Expand requires singleton source dimensions");
    if (sizes[i] == sizes_[source]) strides[i] = strides_[source];
  }
  return TensorLayout(sizes, strides, storage_offset_);
}

}  // namespace infini_train
