#pragma once

#include <cstddef>
#include <cstdint>

#include "infini_train/include/device.h"

namespace infini_train {

class StorageImpl {
 public:
  StorageImpl(Device device, size_t size_bytes);
  ~StorageImpl();

  StorageImpl(const StorageImpl &) = delete;
  StorageImpl &operator=(const StorageImpl &) = delete;

  void *DataPtr();
  const void *DataPtr() const;

  Device GetDevice() const;
  size_t Size() const;

  uint64_t Version() const;
  void BumpVersion();

 private:
  Device device_;
  size_t size_bytes_ = 0;
  void *data_ = nullptr;
  uint64_t version_counter_ = 0;
};

// Backward-compatible alias for existing framework and external backend callers.
using TensorBuffer = StorageImpl;

}  // namespace infini_train
