#include "infini_train/include/core/runtime/device_guard.h"

#include <format>
#include <memory>
#include <ostream>
#include <string>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/runtime_common.h"

namespace infini_train::core {

// DeviceGuardImpl (base fallback: FATAL only)
void DeviceGuardImpl::Initialize() {}

void DeviceGuardImpl::SetDevice(Device) const {
  LOG(FATAL) << "DeviceGuardImpl::SetDevice is not implemented.";
}

int DeviceGuardImpl::DeviceCount() const {
  LOG(FATAL) << "DeviceGuardImpl::DeviceCount is not implemented.";
  return -1;  // unreachable
}

Stream *DeviceGuardImpl::GetStream(Device) const {
  LOG(FATAL) << "DeviceGuardImpl::GetStream is not implemented.";
  return nullptr;  // unreachable
}

Stream *DeviceGuardImpl::ExchangeStream(Device, Stream *) const {
  LOG(FATAL) << "DeviceGuardImpl::ExchangeStream is not implemented.";
  return nullptr;  // unreachable
}

Stream *DeviceGuardImpl::CreateStream(Device) const {
  LOG(FATAL) << "DeviceGuardImpl::CreateStream is not implemented.";
  return nullptr;  // unreachable
}

Stream *DeviceGuardImpl::CreateStreamWithPriority(Device, int) const {
  LOG(FATAL) << "DeviceGuardImpl::CreateStreamWithPriority is not implemented.";
  return nullptr;  // unreachable
}

void DeviceGuardImpl::DestroyStream(Stream *) const {
  LOG(FATAL) << "DeviceGuardImpl::DestroyStream is not implemented.";
}

void DeviceGuardImpl::GetStreamPriorityRange(int *, int *) const {
  LOG(FATAL) << "DeviceGuardImpl::GetStreamPriorityRange is not implemented.";
}

void DeviceGuardImpl::EventCreate(Event **) const {
  LOG(FATAL) << "DeviceGuardImpl::EventCreate is not implemented.";
}

void DeviceGuardImpl::EventCreateWithFlags(Event **, EventFlag) const {
  LOG(FATAL) << "DeviceGuardImpl::EventCreateWithFlags is not implemented.";
}

void DeviceGuardImpl::EventDestroy(Event *) const {
  LOG(FATAL) << "DeviceGuardImpl::EventDestroy is not implemented.";
}

void DeviceGuardImpl::EventRecord(Event *, Stream *) const {
  LOG(FATAL) << "DeviceGuardImpl::EventRecord is not implemented.";
}

void DeviceGuardImpl::StreamWaitEvent(Stream *, Event *, uint32_t) const {
  LOG(FATAL) << "DeviceGuardImpl::StreamWaitEvent is not implemented.";
}

RuntimeStatus DeviceGuardImpl::EventSynchronize(Event *) const {
  LOG(FATAL) << "DeviceGuardImpl::EventSynchronize is not implemented.";
  return RuntimeStatus::kError;  // unreachable
}

RuntimeStatus DeviceGuardImpl::EventQuery(Event *) const {
  LOG(FATAL) << "DeviceGuardImpl::EventQuery is not implemented.";
  return RuntimeStatus::kError;  // unreachable
}

float DeviceGuardImpl::EventElapsedTime(Event *, Event *) const {
  LOG(FATAL) << "DeviceGuardImpl::EventElapsedTime is not implemented.";
  return 0.0f;  // unreachable
}

void DeviceGuardImpl::SynchronizeDevice(Device) const {
  LOG(FATAL) << "DeviceGuardImpl::SynchronizeDevice is not implemented.";
}

void DeviceGuardImpl::SynchronizeStream(Stream *) const {
  LOG(FATAL) << "DeviceGuardImpl::SynchronizeStream is not implemented.";
}

BlasHandle *DeviceGuardImpl::GetBlasHandle(Device device) const {
  LOG(FATAL) << "DeviceGuardImpl::GetBlasHandle is not implemented.";
  return nullptr;  // unreachable
}

void DeviceGuardImpl::MallocAsync(void **dev_ptr, size_t size, Stream *stream) {
  LOG(FATAL) << "DeviceGuardImpl::MallocAsync is not implemented.";
}

void DeviceGuardImpl::FreeAsync(void *dev_ptr, Stream *stream) {
  LOG(FATAL) << "DeviceGuardImpl::FreeAsync is not implemented";
}

void DeviceGuardImpl::MemcpyAsync(void *dst, const void *src, size_t count,
                                  MemcpyKind kind, Stream *stream) {
  LOG(FATAL) << "DeviceGuardImpl::MemcpyAsync is not implemented";
}

void DeviceGuardImpl::ResetMemPoolHighWatermarks(Device device) const {
  LOG(FATAL)
      << "DeviceGuardImpl::ResetMemPoolHighWatermarks is not implemented.";
}

std::pair<size_t, size_t> DeviceGuardImpl::GetMemPoolPeakMB(
    Device device) const {
  LOG(FATAL) << "DeviceGuardImpl::GetMemPoolPeakMB is not implemented for "
                "device type {} (index {}).";
  return {0, 0};  // unreachable
}

// DeviceGuard
DeviceGuard::DeviceGuard(Device device)
    : impl_(GetDeviceGuardImpl(device.type())) {
  original_device_ = impl_->GetDevice();
  if (original_device_ != device) impl_->SetDevice(device);
  current_device_ = device;
}

void DeviceGuard::SetDevice(Device device) {
  if (current_device_ == device) {
    return;
  }
  impl_->SetDevice(device);
  current_device_ = device;
}

Device DeviceGuard::current_device() const { return current_device_; }

Device DeviceGuard::original_device() const { return original_device_; }

DeviceGuard::~DeviceGuard() {
  // The backend device may also have changed outside SetDevice().
  if (impl_->GetDevice() != original_device_)
    impl_->SetDevice(original_device_);
}

// DeviceGuardImplRegistry
DeviceGuardImplRegistry &DeviceGuardImplRegistry::Instance() {
  static DeviceGuardImplRegistry instance;
  return instance;
}

void DeviceGuardImplRegistry::Register(Device::DeviceType type,
                                       std::unique_ptr<DeviceGuardImpl> impl) {
  if (type != impl->Type()) {
    LOG(FATAL) << std::format(
        "Register device guard impl with type {}, but as type {}",
        static_cast<int>(impl->Type()), static_cast<int>(type));
  }

  auto &slot = impls_.at(static_cast<size_t>(type));
  if (slot) {
    LOG(FATAL) << std::format("DeviceGuardImpl for type {} already registered",
                              static_cast<int>(type));
  }

  slot = std::move(impl);
}

bool DeviceGuardImplRegistry::Has(Device::DeviceType type) const {
  const auto index = static_cast<size_t>(type);
  return index < impls_.size() && impls_[index];
}

DeviceGuardImpl *DeviceGuardImplRegistry::Get(Device::DeviceType type) const {
  const auto index = static_cast<size_t>(type);
  if (index >= impls_.size() || !impls_[index]) {
    LOG(FATAL) << "No DeviceGuardImpl registered for type "
               << static_cast<int>(type);
  }
  return impls_[index].get();
}

DeviceGuardImpl *GetDeviceGuardImpl(Device::DeviceType type) {
  auto *impl = DeviceGuardImplRegistry::Instance().Get(type);
  impl->Initialize();
  return impl;
}

}  // namespace infini_train::core
