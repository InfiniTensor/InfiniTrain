#include "infini_train/include/storage.h"

#include "infini_train/include/core/runtime/device_guard.h"

namespace infini_train {

StorageImpl::StorageImpl(Device device, size_t size_bytes)
    : device_(device), size_bytes_(size_bytes) {
  if (size_bytes_ == 0) {
    return;
  }
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->MallocAsync(&data_, size_bytes_, impl->GetStream(device_));
}

StorageImpl::~StorageImpl() {
  if (data_ == nullptr) {
    return;
  }
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
  data_ = nullptr;
}

void *StorageImpl::DataPtr() { return data_; }

const void *StorageImpl::DataPtr() const { return data_; }

Device StorageImpl::GetDevice() const { return device_; }

size_t StorageImpl::Size() const { return size_bytes_; }

uint64_t StorageImpl::Version() const { return version_counter_; }

void StorageImpl::BumpVersion() { ++version_counter_; }

}  // namespace infini_train
