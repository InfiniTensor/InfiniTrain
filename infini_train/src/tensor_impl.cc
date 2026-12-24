#include "infini_train/include/tensor_impl.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/utils/view_utils.h"

namespace infini_train {

TensorImpl::TensorImpl(const std::vector<int64_t> &sizes, DataType dtype,
                       Device device)
    : storage_offset_(0),
      sizes_(sizes),
      strides_(utils::ComputeDefaultStrides(sizes)),
      num_elements_(utils::ComputeNumElements(sizes)),
      dtype_(dtype) {
  storage_ = std::make_shared<StorageImpl>(
      device, kDataTypeToSize.at(dtype_) * num_elements_);
  RefreshContiguityFlags();
}

TensorImpl::TensorImpl(std::shared_ptr<StorageImpl> storage,
                       int64_t storage_offset, std::vector<int64_t> sizes,
                       std::vector<int64_t> strides, DataType dtype)
    : storage_(std::move(storage)),
      storage_offset_(storage_offset),
      sizes_(std::move(sizes)),
      strides_(std::move(strides)),
      num_elements_(utils::ComputeNumElements(sizes_)),
      dtype_(dtype) {
  ValidateStorageBounds();
  RefreshContiguityFlags();
}

Device TensorImpl::GetDevice() const {
  return storage_ ? storage_->GetDevice() : Device();
}

void *TensorImpl::DataPtr() {
  if (!storage_ || storage_->DataPtr() == nullptr) {
    return nullptr;
  }
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  return static_cast<uint8_t *>(storage_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * elem_size;
}

const void *TensorImpl::DataPtr() const {
  if (!storage_ || storage_->DataPtr() == nullptr) {
    return nullptr;
  }
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  return static_cast<const uint8_t *>(storage_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * elem_size;
}

const std::shared_ptr<StorageImpl> &TensorImpl::Storage() const {
  return storage_;
}

int64_t TensorImpl::StorageOffset() const { return storage_offset_; }

const std::vector<int64_t> &TensorImpl::Sizes() const { return sizes_; }

const std::vector<int64_t> &TensorImpl::Strides() const { return strides_; }

size_t TensorImpl::NumElements() const { return num_elements_; }

size_t TensorImpl::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

DataType TensorImpl::Dtype() const { return dtype_; }

bool TensorImpl::IsContiguous() const { return is_contiguous_; }

bool TensorImpl::IsNonOverlappingAndDense() const {
  return is_non_overlapping_and_dense_;
}

void TensorImpl::SetStorageAndOffset(std::shared_ptr<StorageImpl> storage,
                                     int64_t storage_offset,
                                     std::vector<int64_t> strides) {
  storage_ = std::move(storage);
  storage_offset_ = storage_offset;
  strides_ = std::move(strides);
  ValidateStorageBounds();
  RefreshContiguityFlags();
}

void TensorImpl::ValidateStorageBounds() const {
  CHECK_EQ(sizes_.size(), strides_.size())
      << "sizes and strides rank mismatch: " << sizes_.size() << " vs "
      << strides_.size();
  CHECK_GE(storage_offset_, 0) << "negative storage_offset is not supported";
  if (num_elements_ == 0) {
    return;
  }
  CHECK(storage_ != nullptr) << "non-empty tensor must have valid StorageImpl";
  int64_t max_elem_offset = storage_offset_;
  for (size_t i = 0; i < sizes_.size(); ++i) {
    CHECK_GE(sizes_[i], 0) << "negative dimension size is not supported";
    CHECK_GE(strides_[i], 0) << "negative stride is not supported";
    if (sizes_[i] > 1) {
      max_elem_offset += (sizes_[i] - 1) * strides_[i];
    }
  }
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_LE(static_cast<size_t>(max_elem_offset + 1) * elem_size,
           storage_->Size())
      << "Tensor view exceeds underlying StorageImpl bounds";
}

void TensorImpl::RefreshContiguityFlags() {
  is_contiguous_ = utils::ComputeContiguous(sizes_, strides_);
  is_non_overlapping_and_dense_ =
      is_contiguous_ || utils::ComputeNonOverlappingAndDense(sizes_, strides_);
}

}  // namespace infini_train
