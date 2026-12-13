#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/storage.h"

namespace infini_train {

class TensorImpl {
 public:
  TensorImpl() = default;
  TensorImpl(const std::vector<int64_t> &sizes, DataType dtype, Device device);
  TensorImpl(std::shared_ptr<StorageImpl> storage, int64_t storage_offset,
             std::vector<int64_t> sizes, std::vector<int64_t> strides,
             DataType dtype);

  Device GetDevice() const;
  void *DataPtr();
  const void *DataPtr() const;

  const std::shared_ptr<StorageImpl> &Storage() const;
  int64_t StorageOffset() const;
  const std::vector<int64_t> &Sizes() const;
  const std::vector<int64_t> &Strides() const;
  size_t NumElements() const;
  size_t SizeInBytes() const;
  DataType Dtype() const;

  bool IsContiguous() const;
  bool IsNonOverlappingAndDense() const;

  void SetStorageAndOffset(std::shared_ptr<StorageImpl> storage,
                           int64_t storage_offset,
                           std::vector<int64_t> strides);

 private:
  void ValidateStorageBounds() const;
  void RefreshContiguityFlags();

  std::shared_ptr<StorageImpl> storage_;
  int64_t storage_offset_ = 0;  // Element offset (aligned with PyTorch).
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;  // Element strides (aligned with PyTorch).
  size_t num_elements_ = 0;
  DataType dtype_ = DataType::kFLOAT32;
  bool is_contiguous_ = true;
  bool is_non_overlapping_and_dense_ = true;
};

}  // namespace infini_train
