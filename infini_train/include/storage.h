#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {

class TensorBuffer;

// Monotonic version counter shared across a tensor and all of its views and
// detached aliases. Bumped on every logical in-place write so autograd's
// SavedTensor check catches stale inputs.
class VersionCounter {
 public:
  VersionCounter() = default;

  uint64_t value() const;
  void bump();

 private:
  std::atomic<uint64_t> value_{0};
};

// Conservative alias-group state shared by a tensor and its views. Once any
// member becomes a non-leaf node in an active autograd graph, in-place writes
// through any alias under grad-enabled mode are rejected instead of silently
// corrupting gradients.
class AliasState {
 public:
  AliasState() = default;

  bool in_autograd_graph() const;
  void MarkInAutogradGraph();

 private:
  std::atomic<bool> in_autograd_graph_{false};
};

// Storage decouples raw device memory ownership (TensorBuffer) from per-tensor
// view geometry (dims, strides, storage_offset). It also maintains a byte-range
// registry for parameters bound into flat DDP buckets via SetData(), so writes
// through overlapping bucket views (e.g. bucket.Narrow(...)) propagate version
// increments and alias checks to the affected parameters while disjoint
// parameters remain independent.
class Storage {
 public:
  Storage(Device device, size_t nbytes);
  explicit Storage(std::shared_ptr<TensorBuffer> buffer);

  static std::shared_ptr<Storage> Wrap(std::shared_ptr<TensorBuffer> buffer);
  static uint64_t CurrentId();

  uint64_t id() const;
  void MarkReadOnly();
  bool is_read_only() const;

  void *data();
  const void *data() const;
  size_t nbytes() const;
  Device device() const;
  const std::shared_ptr<TensorBuffer> &buffer() const;

  // True when any bucket/parameter byte range has been registered on this
  // storage, allowing non-bucket tensors to skip ByteRange() computation.
  bool has_ranges() const;

  void RegisterRange(size_t byte_lo, size_t byte_hi,
                     std::shared_ptr<VersionCounter> version,
                     std::shared_ptr<AliasState> alias);

  // Bumps every registered range overlapping [byte_lo, byte_hi), skipping
  // `skip_version` so the writer's own counter is not bumped twice.
  void NotifyRangeWrite(size_t byte_lo, size_t byte_hi,
                        const VersionCounter *skip_version);

  // True if any registered range overlapping [byte_lo, byte_hi) belongs to an
  // active autograd graph.
  bool HasOverlappingAutogradAlias(size_t byte_lo, size_t byte_hi) const;

 private:
  struct BoundRange {
    size_t byte_lo = 0;
    size_t byte_hi = 0;
    std::weak_ptr<VersionCounter> version;
    std::weak_ptr<AliasState> alias;
  };

  std::shared_ptr<TensorBuffer> buffer_;
  uint64_t id_ = 0;
  std::atomic<bool> read_only_{false};
  std::atomic<bool> has_ranges_{false};
  mutable std::mutex ranges_mutex_;
  std::vector<BoundRange> ranges_;
};

}  // namespace infini_train
