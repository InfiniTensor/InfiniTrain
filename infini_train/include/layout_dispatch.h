#pragma once

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {
enum class DataType : int8_t;

enum class LayoutRole { kRead, kWrite, kReadWrite, kUnknown };
enum class LayoutPath { kDirect, kMaterialize, kLegacy, kReject };
enum class CopyKind { kGather, kScatter, kSnapshot, kTransfer };
enum class LayoutStatus { kCompleted, kSubmitted, kRejected, kFailed };

struct LayoutArgument {
  LayoutRole role;
  Device device;
  DataType dtype;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t offset;
  bool contiguous;
  bool overlapping;
  uint64_t storage;
  uint64_t version;
};

struct LayoutCopy {
  CopyKind kind;
  size_t argument;
  Device from;
  Device to;
  size_t bytes;
};

struct LayoutRecord {
  uint64_t id;
  uint64_t parent;
  std::string op;
  bool backward;
  bool force_legacy;
  Device device;
  std::string kernel;
  LayoutPath path;
  bool supports_layout = false;
  std::string reason;
  LayoutStatus status;
  std::vector<LayoutArgument> arguments;
  std::vector<LayoutCopy> copies;
};

struct LayoutCounts {
  std::array<uint64_t, 4> calls{};
  uint64_t copies = 0;
  uint64_t bytes = 0;
};

// Detail collection is opt-in. Use one receiver per execution thread.
struct Feedback {
  explicit Feedback(size_t capacity);
  const size_t capacity;
  std::vector<LayoutRecord> records;
  uint64_t dropped = 0;
};

struct LayoutOptions {
  bool enabled = true;
  bool force_legacy = false;
  std::shared_ptr<Feedback> feedback;
  // Opt in before graph construction. This policy is independent of tracing
  // and force_legacy, which only selects equivalent consumer kernels.
  bool shared_views = false;
};

const LayoutOptions &CurrentLayoutOptions();
LayoutCounts CurrentLayoutCounts();

class LayoutGuard {
 public:
  explicit LayoutGuard(LayoutOptions options);
  ~LayoutGuard();
  LayoutGuard(const LayoutGuard &) = delete;
  LayoutGuard &operator=(const LayoutGuard &) = delete;

 private:
  LayoutOptions previous_;
};

}  // namespace infini_train
