#include "infini_train/include/storage_impl.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"

namespace infini_train {
namespace {

uint64_t NextStorageId() {
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

StorageImpl::StorageImpl(Device device, size_t size_bytes)
    : device_(device), size_(size_bytes), unique_id_(NextStorageId()) {
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->MallocAsync(&data_, size_, impl->GetStream(device_));
}

StorageImpl::~StorageImpl() {
  if (data_ == nullptr) {
    return;
  }
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void *StorageImpl::DataPtr() { return data_; }

const void *StorageImpl::DataPtr() const { return data_; }

Device StorageImpl::GetDevice() const { return device_; }

size_t StorageImpl::Size() const { return size_; }

size_t StorageImpl::Nbytes() const { return size_; }

uint64_t StorageImpl::UniqueId() const { return unique_id_; }

uint64_t StorageImpl::Version() const {
  return version_.load(std::memory_order_acquire);
}

void StorageImpl::BumpVersion() {
  version_.fetch_add(1, std::memory_order_release);
}

}  // namespace infini_train
