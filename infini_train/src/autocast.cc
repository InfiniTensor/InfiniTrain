#include "infini_train/include/autocast.h"

#include <algorithm>
#include <compare>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor.h"

namespace infini_train {

namespace {
struct AutocastCacheKey {
  uint64_t storage_id;
  uint64_t storage_version;
  int64_t storage_offset;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  int target_dtype;
  int dev_type;
  int dev_idx;

  bool operator<(const AutocastCacheKey &o) const {
    return std::tie(storage_id, storage_version, storage_offset, dims, strides,
                    target_dtype, dev_type, dev_idx) <
           std::tie(o.storage_id, o.storage_version, o.storage_offset, o.dims,
                    o.strides, o.target_dtype, o.dev_type, o.dev_idx);
  }
};

struct AutocastCacheState {
  std::mutex mu;
  std::map<AutocastCacheKey, std::shared_ptr<Tensor>> entries;
  std::deque<AutocastCacheKey> fifo;
  // Tracks (storage_id -> last_seen_version) purely in host metadata (0 GPU
  // bytes). GPU caching is only activated once the runtime observes the exact
  // same (storage_id, storage_version) cast twice (e.g., activation
  // recomputation, gradient accumulation, or tied weights), avoiding allocator
  // churn on single-pass training.
  std::unordered_map<uint64_t, uint64_t> last_seen_version;
  bool repeat_cast_detected = false;
  size_t cached_bytes = 0;
};

AutocastCacheState &GetAutocastCache() {
  // Heap-allocated to avoid static destruction order races with backend pools.
  static auto *state = new AutocastCacheState();
  return *state;
}

size_t GetMaxAutocastCacheBytes() {
  static const size_t kLimit = []() -> size_t {
    if (const char *env = std::getenv("INFINITRAIN_AUTOCAST_CACHE_MB")) {
      char *end = nullptr;
      const long long mb = std::strtoll(env, &end, 10);
      if (end != env && mb >= 0) {
        return static_cast<size_t>(mb) << 20;
      }
    }
    // 512 MB budget once repeat-cast reuse is detected (e.g., recompute /
    // grad_accum), 0 bytes allocated during single-pass training.
    return 512ULL << 20;
  }();
  return kLimit;
}
}  // namespace

std::shared_ptr<Tensor> GetCachedAutocastTensor(
    const std::shared_ptr<Tensor> &tensor, DataType target_dtype) {
  if (!tensor || tensor->Dtype() == target_dtype) {
    return tensor;
  }
  const size_t max_bytes = GetMaxAutocastCacheBytes();
  const size_t out_bytes =
      tensor->NumElements() * kDataTypeToSize.at(target_dtype);
  // Only cache leaf trainable parameters (not transient activations) that fit
  // cleanly within the cache budget.
  if (max_bytes == 0 || !tensor->is_leaf() || tensor->grad_fn() ||
      !tensor->requires_grad() || out_bytes == 0 ||
      out_bytes > (max_bytes / 2)) {
    return std::make_shared<Tensor>(tensor->To(target_dtype));
  }

  const auto &storage = tensor->Storage();
  const uint64_t sid = storage->UniqueId();
  const uint64_t ver = storage->Version();
  const Device dev = tensor->GetDevice();

  auto &cache = GetAutocastCache();
  bool should_cache = false;
  AutocastCacheKey key{};
  {
    std::lock_guard<std::mutex> lock(cache.mu);
    auto seen_it = cache.last_seen_version.find(sid);
    if (seen_it != cache.last_seen_version.end() && seen_it->second == ver) {
      cache.repeat_cast_detected = true;
    } else {
      cache.last_seen_version[sid] = ver;
    }
    should_cache = cache.repeat_cast_detected;
    if (should_cache) {
      key = AutocastCacheKey{
          sid,
          ver,
          tensor->StorageOffset(),
          tensor->Dims(),
          tensor->Strides(),
          static_cast<int>(target_dtype),
          static_cast<int>(dev.type()),
          dev.index(),
      };
      auto it = cache.entries.find(key);
      if (it != cache.entries.end()) {
        return it->second;
      }
    }
  }

  auto casted = std::make_shared<Tensor>(tensor->To(target_dtype));
  if (!should_cache) {
    return casted;
  }

  {
    std::lock_guard<std::mutex> lock(cache.mu);
    // Re-check storage version in case an in-place mutation raced with To().
    if (storage->Version() != key.storage_version) {
      return casted;
    }
    auto it = cache.entries.find(key);
    if (it != cache.entries.end()) {
      return it->second;
    }
    while (!cache.fifo.empty() && cache.cached_bytes + out_bytes > max_bytes) {
      const auto &evict_key = cache.fifo.front();
      auto evict_it = cache.entries.find(evict_key);
      if (evict_it != cache.entries.end()) {
        cache.cached_bytes -= evict_it->second->SizeInBytes();
        cache.entries.erase(evict_it);
      }
      cache.fifo.pop_front();
    }
    cache.entries.emplace(key, casted);
    cache.fifo.push_back(key);
    cache.cached_bytes += out_bytes;
  }
  return casted;
}

void InvalidateAutocastCacheForStorage(uint64_t storage_id) {
  auto &cache = GetAutocastCache();
  std::lock_guard<std::mutex> lock(cache.mu);
  if (cache.entries.empty()) {
    return;
  }
  for (auto it = cache.entries.begin(); it != cache.entries.end();) {
    if (it->first.storage_id == storage_id) {
      cache.cached_bytes -= it->second->SizeInBytes();
      it = cache.entries.erase(it);
    } else {
      ++it;
    }
  }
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
