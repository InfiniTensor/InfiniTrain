#include "infini_train/include/autocast.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <vector>

#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
struct AutocastWeightKey {
  const TensorBuffer *buf;
  int device_idx;
  int target_dtype;
  size_t byte_offset;

  bool operator==(const AutocastWeightKey &o) const noexcept {
    return buf == o.buf && device_idx == o.device_idx &&
           target_dtype == o.target_dtype && byte_offset == o.byte_offset;
  }
};

struct AutocastWeightKeyHash {
  size_t operator()(const AutocastWeightKey &k) const noexcept {
    size_t h = reinterpret_cast<uintptr_t>(k.buf);
    h ^= static_cast<size_t>(k.device_idx) * 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    h ^= static_cast<size_t>(k.target_dtype) * 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= k.byte_offset + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct AutocastWeightEntry {
  std::weak_ptr<TensorBuffer> owner;
  uint64_t version = 0;
  std::vector<int64_t> dims;
  std::shared_ptr<Tensor> cached;
};

bool AutocastWeightCacheEnabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("INFINI_TRAIN_AUTOCAST_WEIGHT_CACHE");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}
}  // namespace

std::shared_ptr<Tensor> AutocastCastTensor(
    const std::shared_ptr<Tensor> &src, DataType target_dtype) {
  if (!AutocastWeightCacheEnabled() || !src || !src->requires_grad() ||
      !src->is_leaf() || !src->IsContiguous() ||
      src->Dtype() != DataType::kFLOAT32 ||
      (target_dtype != DataType::kBFLOAT16 &&
       target_dtype != DataType::kFLOAT16) ||
      (src->GetDevice().type() != Device::DeviceType::kCUDA &&
       src->GetDevice().type() != Device::DeviceType::kPrivateUse1)) {
    return std::make_shared<Tensor>(src->To(target_dtype));
  }

  auto weak_buf = src->BufferWeak();
  auto buf = weak_buf.lock();
  if (!buf) {
    return std::make_shared<Tensor>(src->To(target_dtype));
  }

  thread_local std::unordered_map<AutocastWeightKey, AutocastWeightEntry,
                                  AutocastWeightKeyHash>
      cache;
  if (cache.size() > 64) {
    for (auto it = cache.begin(); it != cache.end();) {
      if (it->second.owner.expired()) {
        it = cache.erase(it);
      } else {
        ++it;
      }
    }
  }

  const uintptr_t data_addr = reinterpret_cast<uintptr_t>(src->DataPtr());
  const uintptr_t buf_addr = reinterpret_cast<uintptr_t>(buf->DataPtr());
  const size_t byte_offset =
      (data_addr >= buf_addr) ? static_cast<size_t>(data_addr - buf_addr) : 0;
  const AutocastWeightKey key{buf.get(),
                              static_cast<int>(src->GetDevice().index()),
                              static_cast<int>(target_dtype), byte_offset};
  const uint64_t ver = buf->Version();
  auto it = cache.find(key);
  if (it != cache.end()) {
    auto alive = it->second.owner.lock();
    if (alive && alive.get() == buf.get() && it->second.version == ver &&
        it->second.dims == src->Dims() && it->second.cached) {
      return it->second.cached;
    }
  }

  auto casted = std::make_shared<Tensor>(src->To(target_dtype));
  cache[key] = AutocastWeightEntry{weak_buf, ver, src->Dims(), casted};
  return casted;
}

AutocastGuard::AutocastGuard(const AutocastContext &context) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context = context;
}

AutocastGuard::AutocastGuard(Device::DeviceType device_type,
                             DataType autocast_dtype) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context.enabled = true;
  tls_autocast_context.device_type = device_type;
  tls_autocast_context.autocast_dtype = autocast_dtype;
}

AutocastGuard::~AutocastGuard() { tls_autocast_context = saved_context_; }

void AutocastGuard::Enable() const { tls_autocast_context.enabled = true; }

void AutocastGuard::Disable() const { tls_autocast_context.enabled = false; }

bool AutocastGuard::IsEnabled() const { return tls_autocast_context.enabled; }

}  // namespace infini_train
