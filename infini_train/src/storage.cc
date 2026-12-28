#include "infini_train/include/storage.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

std::atomic<uint64_t> g_next_storage_id{0};

uint64_t NextStorageId() {
  return g_next_storage_id.fetch_add(1, std::memory_order_relaxed) + 1;
}

bool RangesOverlap(size_t lo1, size_t hi1, size_t lo2, size_t hi2) {
  return lo1 < hi2 && lo2 < hi1;
}

}  // namespace

uint64_t VersionCounter::value() const {
  return value_.load(std::memory_order_relaxed);
}

void VersionCounter::bump() { value_.fetch_add(1, std::memory_order_relaxed); }

bool AliasState::in_autograd_graph() const {
  return in_autograd_graph_.load(std::memory_order_relaxed);
}

void AliasState::MarkInAutogradGraph() {
  in_autograd_graph_.store(true, std::memory_order_relaxed);
}

Storage::Storage(Device device, size_t nbytes)
    : buffer_(std::make_shared<TensorBuffer>(device, nbytes)),
      id_(NextStorageId()) {}

Storage::Storage(std::shared_ptr<TensorBuffer> buffer)
    : buffer_(std::move(buffer)), id_(NextStorageId()) {
  CHECK(buffer_ != nullptr);
}

std::shared_ptr<Storage> Storage::Wrap(std::shared_ptr<TensorBuffer> buffer) {
  return std::make_shared<Storage>(std::move(buffer));
}

uint64_t Storage::CurrentId() {
  return g_next_storage_id.load(std::memory_order_relaxed);
}

uint64_t Storage::id() const { return id_; }

void Storage::MarkReadOnly() {
  read_only_.store(true, std::memory_order_release);
}

bool Storage::is_read_only() const {
  return read_only_.load(std::memory_order_acquire);
}

void *Storage::data() { return buffer_->DataPtr(); }

const void *Storage::data() const { return buffer_->DataPtr(); }

size_t Storage::nbytes() const { return buffer_->Size(); }

Device Storage::device() const { return buffer_->GetDevice(); }

const std::shared_ptr<TensorBuffer> &Storage::buffer() const { return buffer_; }

bool Storage::has_ranges() const {
  return has_ranges_.load(std::memory_order_acquire);
}

void Storage::RegisterRange(size_t byte_lo, size_t byte_hi,
                            std::shared_ptr<VersionCounter> version,
                            std::shared_ptr<AliasState> alias) {
  if (byte_lo >= byte_hi) {
    return;
  }
  std::lock_guard<std::mutex> lock(ranges_mutex_);
  ranges_.erase(std::remove_if(ranges_.begin(), ranges_.end(),
                               [](const BoundRange &r) {
                                 return r.version.expired() &&
                                        r.alias.expired();
                               }),
                ranges_.end());
  // Deduplicate by VersionCounter identity so repeated registrations (e.g.
  // root bucket range when binding multiple parameters) stay bounded.
  for (auto &r : ranges_) {
    auto existing_v = r.version.lock();
    if (existing_v && existing_v.get() == version.get()) {
      r.byte_lo = std::min(r.byte_lo, byte_lo);
      r.byte_hi = std::max(r.byte_hi, byte_hi);
      if (r.alias.expired() && alias) {
        r.alias = std::move(alias);
      }
      return;
    }
  }
  ranges_.push_back({byte_lo, byte_hi, std::move(version), std::move(alias)});
  has_ranges_.store(true, std::memory_order_release);
}

void Storage::NotifyRangeWrite(size_t byte_lo, size_t byte_hi,
                               const VersionCounter *skip_version) {
  if (byte_lo >= byte_hi || !has_ranges_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lock(ranges_mutex_);
  bool any_expired = false;
  for (const auto &r : ranges_) {
    auto v = r.version.lock();
    if (!v) {
      any_expired = true;
      continue;
    }
    if (v.get() == skip_version) {
      continue;
    }
    if (RangesOverlap(byte_lo, byte_hi, r.byte_lo, r.byte_hi)) {
      v->bump();
    }
  }
  if (any_expired) {
    ranges_.erase(std::remove_if(ranges_.begin(), ranges_.end(),
                                 [](const BoundRange &r) {
                                   return r.version.expired() &&
                                          r.alias.expired();
                                 }),
                  ranges_.end());
  }
}

bool Storage::HasOverlappingAutogradAlias(size_t byte_lo,
                                          size_t byte_hi) const {
  if (byte_lo >= byte_hi || !has_ranges_.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(ranges_mutex_);
  for (const auto &r : ranges_) {
    if (!RangesOverlap(byte_lo, byte_hi, r.byte_lo, r.byte_hi)) {
      continue;
    }
    if (auto a = r.alias.lock(); a && a->in_autograd_graph()) {
      return true;
    }
  }
  return false;
}

}  // namespace infini_train
