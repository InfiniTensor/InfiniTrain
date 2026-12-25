#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#ifdef USE_CUDA
#include "infini_train/include/core/runtime/tensor_access.h"

#include "infini_train/src/core/runtime/cuda/cuda_tensor_access.h"
#endif

namespace infini_train {

#ifndef USE_CUDA
struct TensorBuffer::StreamUses {};
#endif

struct TensorBuffer::ParameterVersions {
  std::mutex mutex;
  std::map<std::pair<size_t, size_t>, std::weak_ptr<ParameterVersion>> ranges;
};

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device),
      size_(size),
      version_(std::make_shared<std::atomic<uint64_t>>(0)) {
  if (size == 0) {
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
#ifdef USE_CUDA
  if (device.type() == Device::DeviceType::kCUDA) {
    stream_uses_ = std::make_unique<StreamUses>(stream);
  }
#endif
  impl->MallocAsync(&data_, size, stream);
#ifdef USE_CUDA
  if (stream_uses_) {
    try {
      core::TensorAccessGuard::RecordAllocation(*this);
    } catch (...) {
      impl->FreeAsync(data_, stream);
      throw;
    }
  }
#endif
}

TensorBuffer::~TensorBuffer() {
  if (!data_) {
    return;
  }
  core::DeviceGuard guard(device_);
#ifdef USE_CUDA
  if (stream_uses_) {
    stream_uses_->Release(data_);
    return;
  }
#endif
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void *TensorBuffer::DataPtr() { return data_; }

const void *TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

const std::shared_ptr<std::atomic<uint64_t>> &TensorBuffer::Version() const {
  return version_;
}

std::shared_ptr<TensorBuffer::ParameterVersion>
TensorBuffer::RegisterParameterVersion(size_t offset, size_t bytes) {
  CHECK_LE(offset, Size());
  CHECK_LE(bytes, Size() - offset);
  const auto end = offset + bytes;
  auto *ranges = parameter_versions_ptr_.load(std::memory_order_acquire);
  if (!ranges) {
    // Parameter bindings are installed when DDP builds the flat buffer.
    static std::mutex initialization_mutex;
    std::lock_guard lock(initialization_mutex);
    if (!parameter_versions_) {
      parameter_versions_ = std::make_unique<ParameterVersions>();
      parameter_versions_ptr_.store(parameter_versions_.get(),
                                    std::memory_order_release);
    }
    ranges = parameter_versions_.get();
  }
  std::lock_guard lock(ranges->mutex);
  const auto key = std::make_pair(offset, end);
  auto next = ranges->ranges.lower_bound(key);
  if (next == ranges->ranges.end() || next->first != key) {
    CHECK(next == ranges->ranges.end() || end <= next->first.first);
    CHECK(next == ranges->ranges.begin() ||
          std::prev(next)->first.second <= offset);
  }
  auto &entry = ranges->ranges[key];
  auto version = entry.lock();
  if (!version) {
    version = std::make_shared<ParameterVersion>(offset, end);
    entry = version;
  }
  return version;
}

void TensorBuffer::MarkModified(size_t offset, size_t bytes) {
  if (bytes == 0) {
    return;
  }
  version_->fetch_add(1, std::memory_order_relaxed);
  if (auto *ranges = parameter_versions_ptr_.load(std::memory_order_acquire)) {
    std::lock_guard lock(ranges->mutex);
    const size_t end = offset + bytes;
    auto it = ranges->ranges.lower_bound({offset, 0});
    if (it != ranges->ranges.begin()) {
      --it;
    }
    for (; it != ranges->ranges.end() && it->first.first < end; ++it) {
      if (it->first.second > offset) {
        if (auto version = it->second.lock()) {
          version->counter.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }
}

}  // namespace infini_train
