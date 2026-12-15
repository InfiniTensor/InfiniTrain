#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/storage_impl.h"

namespace infini_train {

/**
 * @brief Stores layout metadata (sizes, strides, storage_offset, dtype) and a
 *        shared reference to the underlying StorageImpl.
 *
 * View operations construct a new TensorImpl pointing to the same StorageImpl
 * without copying element data.
 */
class TensorImpl {
 public:
  TensorImpl(const std::vector<int64_t> &sizes, DataType dtype, Device device);

  TensorImpl(std::shared_ptr<StorageImpl> storage, int64_t storage_offset,
             std::vector<int64_t> sizes, std::vector<int64_t> strides,
             DataType dtype);

  const std::shared_ptr<StorageImpl> &Storage() const;
  Device GetDevice() const;

  void *DataPtr();
  const void *DataPtr() const;

  int64_t StorageOffset() const;
  size_t ByteOffset() const;

  const std::vector<int64_t> &Sizes() const;
  const std::vector<int64_t> &Strides() const;
  int64_t NumElements() const;
  DataType Dtype() const;
  size_t SizeInBytes() const;

  bool IsContiguous() const;
  bool HasBroadcastStride() const;
  // Returns true if the tensor's elements form a tight, gap-free permutation of
  // a contiguous storage span starting at storage_offset_ (zero broadcast dims).
  bool IsCompactPermutation() const;
  // Returns true if `dim` is the innermost contiguous axis (stride == 1) and
  // all outer dims form a compact permutation of [outer_numel, sizes_[dim]].
  bool IsInnerContiguousCompactPermutation(int64_t dim) const;

  // Centralized layout helpers (aligned with PyTorch TensorImpl / TensorUtils).
  static std::vector<int64_t> ComputeContiguousStrides(
      const std::vector<int64_t> &sizes);

  static int64_t ComputeNumElements(const std::vector<int64_t> &sizes);

  static bool ComputeContiguous(const std::vector<int64_t> &sizes,
                                const std::vector<int64_t> &strides);

  static bool ComputeCompactPermutation(const std::vector<int64_t> &sizes,
                                        const std::vector<int64_t> &strides);

  static std::vector<int64_t> InferViewShape(
      int64_t numel, const std::vector<int64_t> &target_shape);

  static std::optional<std::vector<int64_t>> ComputeViewStrides(
      const std::vector<int64_t> &old_sizes,
      const std::vector<int64_t> &old_strides,
      const std::vector<int64_t> &new_sizes);

  static std::pair<std::vector<int64_t>, std::vector<int64_t>>
  ComputeExpandSizesAndStrides(const std::vector<int64_t> &old_sizes,
                               const std::vector<int64_t> &old_strides,
                               const std::vector<int64_t> &target_sizes);

 private:
  void ValidateMetadata() const;

  std::shared_ptr<StorageImpl> storage_;
  int64_t storage_offset_ = 0;
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;
  int64_t num_elements_ = 0;
  DataType dtype_ = DataType::kFLOAT32;
  bool is_contiguous_ = true;
};

}  // namespace infini_train
