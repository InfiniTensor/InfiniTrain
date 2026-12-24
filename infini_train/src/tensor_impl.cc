#include "infini_train/include/tensor_impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/storage_impl.h"

namespace infini_train {

TensorImpl::TensorImpl(const std::vector<int64_t> &sizes, DataType dtype,
                       Device device)
    : storage_offset_(0),
      sizes_(sizes),
      strides_(ComputeContiguousStrides(sizes)),
      num_elements_(ComputeNumElements(sizes)),
      dtype_(dtype),
      is_contiguous_(true) {
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  storage_ = std::make_shared<StorageImpl>(
      device, elem_size * static_cast<size_t>(num_elements_));
  ValidateMetadata();
}

TensorImpl::TensorImpl(std::shared_ptr<StorageImpl> storage,
                       int64_t storage_offset, std::vector<int64_t> sizes,
                       std::vector<int64_t> strides, DataType dtype)
    : storage_(std::move(storage)),
      storage_offset_(storage_offset),
      sizes_(std::move(sizes)),
      strides_(std::move(strides)),
      num_elements_(ComputeNumElements(sizes_)),
      dtype_(dtype),
      is_contiguous_(ComputeContiguous(sizes_, strides_)) {
  ValidateMetadata();
}

void TensorImpl::ValidateMetadata() const {
  CHECK(storage_ != nullptr) << "TensorImpl requires a non-null StorageImpl.";
  CHECK_GE(storage_offset_, 0) << "storage_offset must be non-negative.";
  CHECK_EQ(sizes_.size(), strides_.size())
      << "sizes and strides must have the same rank.";

  if (num_elements_ == 0) {
    return;
  }

  int64_t max_offset = storage_offset_;
  for (size_t i = 0; i < sizes_.size(); ++i) {
    CHECK_GE(sizes_[i], 0) << "Tensor size at dim " << i << " must be >= 0.";
    CHECK_GE(strides_[i], 0)
        << "Tensor stride at dim " << i << " must be >= 0.";
    if (sizes_[i] > 1) {
      max_offset += (sizes_[i] - 1) * strides_[i];
    }
  }

  const size_t elem_size = kDataTypeToSize.at(dtype_);
  const size_t required_bytes = static_cast<size_t>(max_offset + 1) * elem_size;
  CHECK_LE(required_bytes, storage_->Size())
      << "Tensor view exceeds underlying StorageImpl bounds: required="
      << required_bytes << " bytes, storage=" << storage_->Size() << " bytes.";
}

const std::shared_ptr<StorageImpl> &TensorImpl::Storage() const {
  return storage_;
}

Device TensorImpl::GetDevice() const { return storage_->GetDevice(); }

void *TensorImpl::DataPtr() {
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  return static_cast<uint8_t *>(storage_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * elem_size;
}

const void *TensorImpl::DataPtr() const {
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  return static_cast<const uint8_t *>(storage_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * elem_size;
}

int64_t TensorImpl::StorageOffset() const { return storage_offset_; }

size_t TensorImpl::ByteOffset() const {
  return static_cast<size_t>(storage_offset_) * kDataTypeToSize.at(dtype_);
}

const std::vector<int64_t> &TensorImpl::Sizes() const { return sizes_; }

const std::vector<int64_t> &TensorImpl::Strides() const { return strides_; }

int64_t TensorImpl::NumElements() const { return num_elements_; }

DataType TensorImpl::Dtype() const { return dtype_; }

size_t TensorImpl::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * static_cast<size_t>(num_elements_);
}

bool TensorImpl::IsContiguous() const { return is_contiguous_; }

bool TensorImpl::HasBroadcastStride() const {
  for (size_t i = 0; i < sizes_.size(); ++i) {
    if (sizes_[i] > 1 && strides_[i] == 0) {
      return true;
    }
  }
  return false;
}

bool TensorImpl::IsCompactPermutation() const {
  return num_elements_ > 0 && storage_offset_ >= 0 &&
         ComputeCompactPermutation(sizes_, strides_);
}

bool TensorImpl::IsInnerContiguousCompactPermutation(int64_t dim) const {
  const int64_t ndim = static_cast<int64_t>(sizes_.size());
  if (ndim == 0 || num_elements_ <= 0 || storage_offset_ < 0) {
    return false;
  }
  const int64_t actual_dim = dim < 0 ? dim + ndim : dim;
  if (actual_dim < 0 || actual_dim >= ndim) {
    return false;
  }
  if (sizes_[actual_dim] > 1 && strides_[actual_dim] != 1) {
    return false;
  }
  if (!ComputeCompactPermutation(sizes_, strides_)) {
    return false;
  }
  const int64_t k = sizes_[actual_dim];
  for (int64_t i = 0; i < ndim; ++i) {
    if (i == actual_dim || sizes_[i] <= 1) {
      continue;
    }
    if (strides_[i] < k || (strides_[i] % k) != 0) {
      return false;
    }
  }
  return true;
}

bool TensorImpl::ComputeCompactPermutation(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &strides) {
  if (sizes.size() != strides.size()) {
    return false;
  }
  std::vector<std::pair<int64_t, int64_t>> stride_size;
  stride_size.reserve(sizes.size());
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 0) {
      return true;
    }
    if (sizes[i] == 1) {
      continue;
    }
    if (strides[i] <= 0) {
      return false;
    }
    stride_size.emplace_back(strides[i], sizes[i]);
  }
  std::sort(stride_size.begin(), stride_size.end());
  int64_t expected = 1;
  for (const auto &[st, sz] : stride_size) {
    if (st != expected) {
      return false;
    }
    expected *= sz;
  }
  return true;
}

std::vector<int64_t> TensorImpl::ComputeContiguousStrides(
    const std::vector<int64_t> &sizes) {
  std::vector<int64_t> strides(sizes.size(), 1);
  int64_t stride = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= sizes[i];
  }
  return strides;
}

int64_t TensorImpl::ComputeNumElements(const std::vector<int64_t> &sizes) {
  int64_t numel = 1;
  for (int64_t s : sizes) {
    CHECK_GE(s, 0) << "Negative dimension size is invalid: " << s;
    numel *= s;
  }
  return numel;
}

bool TensorImpl::ComputeContiguous(const std::vector<int64_t> &sizes,
                                   const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  if (sizes.empty()) {
    return true;
  }
  for (int64_t s : sizes) {
    if (s == 0) {
      return true;
    }
  }
  int64_t expected_stride = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    const int64_t size = sizes[i];
    if (size != 1) {
      if (strides[i] != expected_stride) {
        return false;
      }
      expected_stride *= size;
    }
  }
  return true;
}

std::vector<int64_t> TensorImpl::InferViewShape(
    int64_t numel, const std::vector<int64_t> &target_shape) {
  std::vector<int64_t> inferred = target_shape;
  int64_t infer_dim = -1;
  int64_t known_product = 1;
  for (size_t i = 0; i < target_shape.size(); ++i) {
    if (target_shape[i] == -1) {
      CHECK_EQ(infer_dim, -1) << "Only one dimension can be inferred (-1).";
      infer_dim = static_cast<int64_t>(i);
    } else {
      CHECK_GE(target_shape[i], 0)
          << "Invalid shape dimension " << target_shape[i] << " at index " << i;
      known_product *= target_shape[i];
    }
  }
  if (infer_dim != -1) {
    CHECK_GT(known_product, 0)
        << "Cannot infer -1 dimension when known dimensions product is 0.";
    CHECK_EQ(numel % known_product, 0)
        << "Shape is invalid for input of size " << numel;
    inferred[infer_dim] = numel / known_product;
  } else {
    CHECK_EQ(known_product, numel) << "Shape element count " << known_product
                                   << " does not match tensor numel " << numel;
  }
  return inferred;
}

std::optional<std::vector<int64_t>> TensorImpl::ComputeViewStrides(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &new_sizes) {
  // Mirrors PyTorch at::detail::computeStride: collapse contiguous chunks in
  // old_sizes/old_strides (ignoring size-1 dims), then match product chunks in
  // new_sizes from right to left.
  if (new_sizes.empty()) {
    return std::vector<int64_t>{};
  }

  const int64_t numel = ComputeNumElements(old_sizes);
  if (numel == 0) {
    return ComputeContiguousStrides(new_sizes);
  }

  std::vector<int64_t> new_strides(new_sizes.size(), 0);

  // Fast path: 0D old tensor with 1 element reshaped into all-1s shape.
  int64_t view_d = static_cast<int64_t>(new_sizes.size()) - 1;
  int64_t chunk_base_stride = 0;
  int64_t chunk_numel = 1;
  int64_t tensor_numel = 1;

  // Walk old dimensions from right to left, merging adjacent contiguous dims
  // into maximal contiguous chunks.
  int64_t tensor_d = static_cast<int64_t>(old_sizes.size()) - 1;
  while (tensor_d >= 0) {
    if (old_sizes[tensor_d] == 1) {
      --tensor_d;
      continue;
    }

    chunk_base_stride = old_strides[tensor_d];
    chunk_numel = old_sizes[tensor_d];
    --tensor_d;

    while (tensor_d >= 0) {
      if (old_sizes[tensor_d] == 1) {
        --tensor_d;
        continue;
      }
      if (old_strides[tensor_d] != chunk_base_stride * chunk_numel) {
        break;
      }
      chunk_numel *= old_sizes[tensor_d];
      --tensor_d;
    }

    tensor_numel = chunk_numel;
    int64_t stride = chunk_base_stride;
    while (view_d >= 0 && tensor_numel > 1) {
      const int64_t view_size = new_sizes[view_d];
      if (view_size == 1) {
        new_strides[view_d] = stride;
        --view_d;
        continue;
      }
      if (tensor_numel % view_size != 0) {
        return std::nullopt;
      }
      new_strides[view_d] = stride;
      stride *= view_size;
      tensor_numel /= view_size;
      --view_d;
    }
    if (tensor_numel != 1) {
      return std::nullopt;
    }
  }

  // Assign strides to any remaining leading size-1 dimensions in new_sizes.
  const int64_t leading_stride =
      (view_d + 1 < static_cast<int64_t>(new_sizes.size()))
          ? new_strides[view_d + 1] * new_sizes[view_d + 1]
          : 1;
  while (view_d >= 0) {
    if (new_sizes[view_d] != 1) {
      return std::nullopt;
    }
    new_strides[view_d] = leading_stride;
    --view_d;
  }

  return new_strides;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>>
TensorImpl::ComputeExpandSizesAndStrides(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &target_sizes) {
  const int64_t old_ndim = static_cast<int64_t>(old_sizes.size());
  const int64_t new_ndim = static_cast<int64_t>(target_sizes.size());
  CHECK_GE(new_ndim, old_ndim)
      << "Expand target rank (" << new_ndim << ") must be >= tensor rank ("
      << old_ndim << ").";

  std::vector<int64_t> expanded_sizes(new_ndim);
  std::vector<int64_t> expanded_strides(new_ndim);

  const int64_t leading_dims = new_ndim - old_ndim;
  for (int64_t i = new_ndim - 1; i >= 0; --i) {
    const int64_t old_idx = i - leading_dims;
    int64_t target = target_sizes[i];
    if (old_idx >= 0) {
      const int64_t src_size = old_sizes[old_idx];
      const int64_t src_stride = old_strides[old_idx];
      if (target == -1) {
        target = src_size;
      }
      CHECK_GE(target, 0) << "Invalid expand size at dim " << i << ": "
                          << target;
      if (src_size == target) {
        expanded_sizes[i] = target;
        expanded_strides[i] = src_stride;
      } else if (src_size == 1) {
        expanded_sizes[i] = target;
        expanded_strides[i] = 0;
      } else {
        LOG(FATAL) << "The expanded size of the tensor (" << target
                   << ") must match the existing size (" << src_size
                   << ") at non-singleton dimension " << i << ".";
      }
    } else {
      CHECK_GE(target, 0) << "Cannot use -1 for newly added leading dimension "
                          << i << ".";
      expanded_sizes[i] = target;
      expanded_strides[i] = 0;
    }
  }
  return {std::move(expanded_sizes), std::move(expanded_strides)};
}

}  // namespace infini_train
