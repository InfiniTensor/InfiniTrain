#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "infini_train/include/device.h"

namespace infini_train {

/**
 * @brief Owns a raw contiguous memory allocation on a host or accelerator
 *        device, decoupled from tensor shape/stride metadata.
 *
 * Multiple TensorImpl views can share a single StorageImpl via shared_ptr.
 */
class StorageImpl {
 public:
  StorageImpl(Device device, size_t size_bytes);
  ~StorageImpl();

  StorageImpl(const StorageImpl &) = delete;
  StorageImpl &operator=(const StorageImpl &) = delete;
  StorageImpl(StorageImpl &&) = delete;
  StorageImpl &operator=(StorageImpl &&) = delete;

  void *DataPtr();
  const void *DataPtr() const;

  Device GetDevice() const;
  size_t Size() const;
  size_t Nbytes() const;
  uint64_t UniqueId() const;

  // Monotonically increasing in-place mutation counter for safe caching and
  // alias/version tracking.
  uint64_t Version() const;
  void BumpVersion();

 private:
  Device device_;
  size_t size_ = 0;
  void *data_ = nullptr;
  uint64_t unique_id_ = 0;
  std::atomic<uint64_t> version_{0};
};

using TensorBuffer = StorageImpl;

}  // namespace infini_train
