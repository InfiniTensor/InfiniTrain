#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"

namespace infini_train::test {

extern int g_fake_runtime_initialize_count;

class FakeStream final : public core::Stream {
 public:
  size_t last_copy = 0;
  size_t largest_copy = 0;
  size_t last_sync = 0;
  size_t d2h_copies = 0;
  size_t h2d_copies = 0;
  size_t d2d_copies = 0;
  std::vector<std::function<void()>>* downloads = nullptr;

  void ResetCopyCounters();
};

class DeferredDownloads {
 public:
  explicit DeferredDownloads(FakeStream* stream);
  ~DeferredDownloads();

  std::vector<std::function<void()>> pending;

 private:
  FakeStream* stream_;
};

class FakeEvent final : public core::Event {
 public:
  bool ready = true;
  int* syncs = nullptr;
  core::Stream* waited_on = nullptr;
};

class FakePrivateUse1GuardImpl final : public core::DeviceGuardImpl {
 public:
  void Initialize() override;

  Device GetDevice() const override;

  void SetDevice(Device device) const override;

  int DeviceCount() const override;

  Device::DeviceType Type() const override;

  core::Stream* GetStream(Device device) const override;

  core::Stream* ExchangeStream(Device device,
                               core::Stream* stream) const override;

  bool stream_ordered = false;
  bool SupportsStreamOrderedMemory() const override;
  const void* staged_source = nullptr;
  bool StagesHostCopy(const void* src) const override;

  core::Stream* CreateStream(Device device) const override;

  core::Stream* CreateStreamWithPriority(Device device, int) const override;

  void DestroyStream(core::Stream* stream) const override;

  void GetStreamPriorityRange(int* low, int* high) const override;

  void EventCreate(core::Event** event) const override;

  void EventCreateWithFlags(core::Event** event,
                            core::EventFlag) const override;

  void EventDestroy(core::Event* event) const override;

  void EventRecord(core::Event*, core::Stream*) const override;

  void StreamWaitEvent(core::Stream* stream, core::Event* event,
                       uint32_t) const override;

  core::RuntimeStatus EventSynchronize(core::Event* event) const override;

  core::RuntimeStatus EventQuery(core::Event* event) const override;

  float EventElapsedTime(core::Event*, core::Event*) const override;

  void SynchronizeDevice(Device) const override;

  void SynchronizeStream(core::Stream* stream) const override;

  void Malloc(void** dev_ptr, size_t size) override;

  void MallocAsync(void** dev_ptr, size_t size, core::Stream*) override;

  void Free(void* dev_ptr) override;

  void FreeAsync(void* dev_ptr, core::Stream*) override;

  void Memcpy(void* dst, const void* src, size_t count,
              core::MemcpyKind) override;

  void MemcpyAsync(void* dst, const void* src, size_t count,
                   core::MemcpyKind kind, core::Stream* stream) override;

  void ResetMemPoolHighWatermarks(Device) const override;

  std::pair<size_t, size_t> GetMemPoolPeakMB(Device) const override;

 private:
  inline static thread_local int8_t current_device_ = 0;
  std::once_flag initialize_once_;
  mutable std::array<FakeStream, 2> default_streams_;
  mutable std::array<core::Stream*, 2> selected_streams_{};
  mutable size_t sequence_ = 0;
};

}  // namespace infini_train::test
