#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infini_train {

// Layout values are measured in elements, independently of dtype and device.
// Negative strides are not supported. A zero stride represents broadcasting.
class TensorLayout {
 public:
  TensorLayout() = default;
  explicit TensorLayout(const std::vector<int64_t> &sizes);
  TensorLayout(const std::vector<int64_t> &sizes,
               const std::vector<int64_t> &strides, size_t storage_offset);

  const std::vector<int64_t> &Sizes() const;
  const std::vector<int64_t> &Strides() const;
  size_t NumElements() const;
  size_t StorageOffset() const;
  // Minimum storage capacity, including the offset. Empty layouts access no
  // elements, but their offset must still lie within or at the end of storage.
  size_t RequiredStorageElements() const;
  bool IsContiguous() const;
  // Convert a row-major logical index to an absolute element index in storage.
  size_t StorageIndex(size_t logical_index) const;
  bool IsNonOverlapping() const;
  TensorLayout Transpose(int64_t dim0, int64_t dim1) const;
  TensorLayout Slice(const std::vector<int64_t> &starts,
                     const std::vector<int64_t> &ends,
                     const std::vector<int64_t> &steps) const;
  TensorLayout View(const std::vector<int64_t> &sizes) const;
  TensorLayout Expand(const std::vector<int64_t> &sizes) const;

 private:
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;
  size_t storage_offset_ = 0;
  size_t num_elements_ = 0;
  size_t required_storage_elements_ = 0;
};

}  // namespace infini_train
