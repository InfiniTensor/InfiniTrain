#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infini_train {
class Tensor;
enum class StridePath { kDense, kView, kStrided, kMaterialized };

struct StrideRecord {
  std::string op;
  size_t input;
  StridePath path;
  std::string reason;
  std::string device;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  size_t offset;
  size_t calls;
  size_t copied_bytes;
};

// Per execution thread. Snapshot owns metadata only, never the storage.
class StrideFeedback {
 public:
  static void Enable(bool enabled);
  static bool Enabled();
  static void ForceContiguous(bool force);
  static bool Forced();
  static void Reset();
  static std::vector<StrideRecord> Snapshot();
  static void Record(std::string_view op, size_t input, const Tensor &tensor,
                     StridePath path, std::string_view reason = {});
};
}  // namespace infini_train
