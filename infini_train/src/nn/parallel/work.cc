#include "infini_train/include/nn/parallel/work.h"

#include <algorithm>
#include <compare>
#include <optional>
#include <ostream>
#include <ratio>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

namespace infini_train::nn::parallel {
namespace {
bool StreamOrdered(Device device, const core::DeviceGuardImpl *impl) {
  return !device.IsCPU() && impl && impl->SupportsStreamOrderedMemory();
}

std::exception_ptr makeRuntimeError(const char *api,
                                    core::RuntimeStatus status) {
  return std::make_exception_ptr(
      std::runtime_error(std::string(api) + " failed with status " +
                         core::RuntimeStatusToString(status)));
}
}  // namespace

Work::Work(Device device, core::CclComm *comm,
           std::shared_ptr<core::Stream> comm_stream)
    : comm_stream_(std::move(comm_stream)), device_(device), comm_(comm) {
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->EventCreateWithFlags(&ready_event_, core::EventFlag::kDisableTiming);
  impl->EventCreateWithFlags(&done_event_, core::EventFlag::kDisableTiming);
}

void Work::KeepAlive(std::shared_ptr<Tensor> tensor,
                     core::Stream *alloc_stream) {
  if (!tensor) {
    return;
  }
  auto storage = TensorAccess::WeakStorage(*tensor).lock();
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  std::lock_guard<std::mutex> lock(mutex_);
  buffers_.push_back({std::move(tensor), std::move(storage), nullptr});
  if (StreamOrdered(device_, impl)) {
    core::DeviceGuard guard(device_);
    auto &ready = buffers_.back().allocation_ready;
    impl->EventCreateWithFlags(&ready, core::EventFlag::kDisableTiming);
    impl->EventRecord(ready,
                      alloc_stream ? alloc_stream : impl->GetStream(device_));
  }
}

void Work::ReleaseBuffers(core::Stream *release_stream) {
  std::optional<core::StreamGuard> guard;
  std::vector<Buffer> buffers;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    buffers.swap(buffers_);
  }
  if (buffers.empty()) {
    return;
  }
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  if (StreamOrdered(device_, impl)) {
    if (release_stream) {
      // SetData may have installed an unrelated allocation on the caller's
      // stream. Only the submitted storage belongs on the comm stream.
      for (auto &buffer : buffers) {
        if (buffer.tensor->Storage() != buffer.storage.get()) {
          buffer.tensor.reset();
        }
      }
      guard.emplace(device_, release_stream);
    }
    // KeepAlive can also retain an allocation made after the collective.
    auto *stream = impl->GetStream(device_);
    for (const auto &buffer : buffers) {
      impl->StreamWaitEvent(stream, buffer.allocation_ready, 0);
      impl->EventDestroy(buffer.allocation_ready);
    }
  }
}

Work::~Work() {
  core::DeviceGuard device_guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  if (!buffers_.empty()) {
    if (StreamOrdered(device_, impl) && comm_stream_) {
      // A dropped (or timed-out) Work may not be the last storage owner.
      // Order later caller-side frees too, without blocking the host.
      impl->StreamWaitEvent(impl->GetStream(device_), done_event_, 0);
      ReleaseBuffers(comm_stream_.get());
    } else {
      if (!device_.IsCPU() &&
          !host_synchronized_.load(std::memory_order_acquire) &&
          impl->EventQuery(done_event_) != core::RuntimeStatus::kSuccess) {
        Synchronize();
      }
      ReleaseBuffers();
    }
  }
  if (ready_event_) {
    impl->EventDestroy(ready_event_);
  }
  if (done_event_) {
    impl->EventDestroy(done_event_);
  }
}

bool Work::WaitBlocking(std::chrono::milliseconds timeout) {
  // Block wait on host
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  const auto finish = [this, impl] {
    host_synchronized_.store(true, std::memory_order_release);
    ReleaseBuffers(StreamOrdered(device_, impl) ? comm_stream_.get() : nullptr);
    return CheckCclStatus();
  };

  // If timeout is not set, then wait till it finishes
  if (timeout <= std::chrono::milliseconds::zero()) {
    if (const auto status = impl->EventSynchronize(done_event_);
        status != core::RuntimeStatus::kSuccess) {
      SetException(makeRuntimeError("EventSynchronize", status));
      return false;
    }
    return finish();
  }

  // If timeout is set, keep querying till time's up
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto query = impl->EventQuery(done_event_);
    if (query == core::RuntimeStatus::kSuccess) {
      return finish();
    }
    if (query != core::RuntimeStatus::kNotReady) {
      SetException(makeRuntimeError("EventQuery", query));
      return false;
    }

    // NOTE(zbl): sleep for a while in case of busy waiting
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }

  if (exception_) {
    // NOTE(zbl): do not throw any c++ exception
    LOG(FATAL) << "Work::WaitBlocking: Error occurs while wait(). ";
  }

  return false;
}

bool Work::WaitNonBlocking() {
  // Non-blocking wait on compute stream
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  auto *stream = impl->GetStream(device_);
  impl->StreamWaitEvent(stream, done_event_, 0);
  // Queue ordered frees on the waiting stream. A backend with immediate
  // frees must retain pending buffers until host completion or destruction.
  if (!StreamOrdered(device_, impl) && !device_.IsCPU() &&
      !host_synchronized_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (buffers_.empty() ||
        impl->EventQuery(done_event_) != core::RuntimeStatus::kSuccess) {
      return true;
    }
    host_synchronized_.store(true, std::memory_order_release);
  }
  ReleaseBuffers();
  return true;
}

void Work::Synchronize() const {
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  const auto status = impl->EventSynchronize(done_event_);
  CHECK(status == core::RuntimeStatus::kSuccess)
      << "Work::Synchronize failed, status="
      << core::RuntimeStatusToString(status);
  host_synchronized_.store(true, std::memory_order_release);
}

bool Work::IsCompleted() const {
  if (completed_.load(std::memory_order_acquire)) {
    return true;
  }

  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  const auto query = impl->EventQuery(done_event_);
  if (query == core::RuntimeStatus::kSuccess) {
    host_synchronized_.store(true, std::memory_order_release);
    const_cast<Work *>(this)->CheckCclStatus();
    return true;
  }
  if (query != core::RuntimeStatus::kNotReady) {
    const_cast<Work *>(this)->SetException(
        makeRuntimeError("EventQuery", query));
    return true;
  }
  return false;
}

bool Work::IsSuccess() const {
  if (!IsCompleted()) {
    return false;
  }
  return success_.load(std::memory_order_acquire) && !exception_;
}

std::exception_ptr Work::exception() const { return exception_; }

core::Event *Work::ready_event() const { return ready_event_; }

core::Event *Work::done_event() const { return done_event_; }

bool Work::CheckCclStatus() {
  if (comm_ != nullptr) {
    auto *impl = core::GetCclImpl(device_.type());
    core::CclStatus async_error = core::CclStatus::kSuccess;
    impl->GetAsyncError(comm_, &async_error);
    if (async_error != core::CclStatus::kSuccess) {
      SetException(std::make_exception_ptr(
          std::runtime_error(std::string("CCL async error: ") +
                             core::CclStatusToString(async_error))));
      return false;
    }
  }
  success_.store(true, std::memory_order_release);
  completed_.store(true, std::memory_order_release);
  return true;
}

void Work::SetException(std::exception_ptr e) {
  std::lock_guard<std::mutex> g(mutex_);
  if (!exception_) {
    exception_ = std::move(e);
  }
  completed_.store(true, std::memory_order_release);
  success_.store(false, std::memory_order_release);
}

}  // namespace infini_train::nn::parallel
