#include "infini_train/include/tensor_layout.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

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

}  // namespace infini_train
