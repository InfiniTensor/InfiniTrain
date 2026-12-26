#include "tests/backend/fake_privateuse1_runtime.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"

namespace infini_train::test {

int g_fake_runtime_initialize_count = 0;

void FakeStream::ResetCopyCounters() {
  d2h_copies = 0;
  h2d_copies = 0;
  d2d_copies = 0;
}

DeferredDownloads::DeferredDownloads(FakeStream* stream) : stream_(stream) {
  stream_->downloads = &pending;
}

DeferredDownloads::~DeferredDownloads() { stream_->downloads = nullptr; }

void FakePrivateUse1GuardImpl::Initialize() {
  std::call_once(initialize_once_, [] { ++g_fake_runtime_initialize_count; });
}

Device FakePrivateUse1GuardImpl::GetDevice() const {
  return Device(Type(), current_device_);
}

void FakePrivateUse1GuardImpl::SetDevice(Device device) const {
  CHECK(device.type() == Type());
  CHECK_GE(device.index(), 0);
  CHECK_LT(device.index(), DeviceCount());
  current_device_ = device.index();
}

int FakePrivateUse1GuardImpl::DeviceCount() const {
  return static_cast<int>(default_streams_.size());
}

Device::DeviceType FakePrivateUse1GuardImpl::Type() const {
  return Device::DeviceType::kPrivateUse1;
}

core::Stream* FakePrivateUse1GuardImpl::GetStream(Device device) const {
  CHECK(device.type() == Type());
  auto* selected = selected_streams_.at(device.index());
  return selected ? selected : &default_streams_.at(device.index());
}

core::Stream* FakePrivateUse1GuardImpl::ExchangeStream(
    Device device, core::Stream* stream) const {
  auto* previous = GetStream(device);
  selected_streams_.at(device.index()) = stream;
  return previous;
}

bool FakePrivateUse1GuardImpl::SupportsStreamOrderedMemory() const {
  return stream_ordered;
}

bool FakePrivateUse1GuardImpl::StagesHostCopy(const void* src) const {
  return src == staged_source;
}

core::Stream* FakePrivateUse1GuardImpl::CreateStream(Device device) const {
  CHECK(device.type() == Type());
  return new FakeStream();
}

core::Stream* FakePrivateUse1GuardImpl::CreateStreamWithPriority(Device device,
                                                                 int) const {
  return CreateStream(device);
}

void FakePrivateUse1GuardImpl::DestroyStream(core::Stream* stream) const {
  delete stream;
}

void FakePrivateUse1GuardImpl::GetStreamPriorityRange(int* low,
                                                      int* high) const {
  *low = 0;
  *high = 0;
}

void FakePrivateUse1GuardImpl::EventCreate(core::Event** event) const {
  *event = new FakeEvent();
}

void FakePrivateUse1GuardImpl::EventCreateWithFlags(core::Event** event,
                                                    core::EventFlag) const {
  EventCreate(event);
}

void FakePrivateUse1GuardImpl::EventDestroy(core::Event* event) const {
  delete event;
}

void FakePrivateUse1GuardImpl::EventRecord(core::Event*, core::Stream*) const {}

void FakePrivateUse1GuardImpl::StreamWaitEvent(core::Stream* stream,
                                               core::Event* event,
                                               uint32_t) const {
  static_cast<FakeEvent*>(event)->waited_on = stream;
}

core::RuntimeStatus FakePrivateUse1GuardImpl::EventSynchronize(
    core::Event* event) const {
  auto* fake = static_cast<FakeEvent*>(event);
  if (fake->syncs) {
    ++*fake->syncs;
  }
  fake->ready = true;
  return core::RuntimeStatus::kSuccess;
}

core::RuntimeStatus FakePrivateUse1GuardImpl::EventQuery(
    core::Event* event) const {
  return static_cast<FakeEvent*>(event)->ready ? core::RuntimeStatus::kSuccess
                                               : core::RuntimeStatus::kNotReady;
}

float FakePrivateUse1GuardImpl::EventElapsedTime(core::Event*,
                                                 core::Event*) const {
  return 0.0F;
}

void FakePrivateUse1GuardImpl::SynchronizeDevice(Device) const {}

void FakePrivateUse1GuardImpl::SynchronizeStream(core::Stream* stream) const {
  auto* fake = static_cast<FakeStream*>(stream);
  if (fake->downloads) {
    for (const auto& copy : *fake->downloads) {
      copy();
    }
    fake->downloads->clear();
  }
  fake->last_sync = ++sequence_;
}

void FakePrivateUse1GuardImpl::Malloc(void** dev_ptr, size_t size) {
  *dev_ptr = ::operator new(size == 0 ? 1 : size);
}

void FakePrivateUse1GuardImpl::MallocAsync(void** dev_ptr, size_t size,
                                           core::Stream*) {
  Malloc(dev_ptr, size);
}

void FakePrivateUse1GuardImpl::Free(void* dev_ptr) {
  ::operator delete(dev_ptr);
}

void FakePrivateUse1GuardImpl::FreeAsync(void* dev_ptr, core::Stream*) {
  Free(dev_ptr);
}

void FakePrivateUse1GuardImpl::Memcpy(void* dst, const void* src, size_t count,
                                      core::MemcpyKind) {
  std::memcpy(dst, src, count);
}

void FakePrivateUse1GuardImpl::MemcpyAsync(void* dst, const void* src,
                                           size_t count, core::MemcpyKind kind,
                                           core::Stream* stream) {
  auto* fake = static_cast<FakeStream*>(stream);
  fake->last_copy = ++sequence_;
  if (count > fake->largest_copy) {
    fake->largest_copy = count;
  }
  if (kind == core::MemcpyKind::kD2H) {
    ++fake->d2h_copies;
  } else if (kind == core::MemcpyKind::kH2D) {
    ++fake->h2d_copies;
  } else if (kind == core::MemcpyKind::kD2D) {
    ++fake->d2d_copies;
  }
  if (fake->downloads && kind == core::MemcpyKind::kD2H) {
    fake->downloads->emplace_back([=] { std::memcpy(dst, src, count); });
  } else {
    Memcpy(dst, src, count, kind);
  }
}

void FakePrivateUse1GuardImpl::ResetMemPoolHighWatermarks(Device) const {}

std::pair<size_t, size_t> FakePrivateUse1GuardImpl::GetMemPoolPeakMB(
    Device) const {
  return {0, 0};
}

}  // namespace infini_train::test
