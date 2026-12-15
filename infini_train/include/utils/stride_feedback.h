#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;

namespace utils {

enum class StrideSupportLevel {
  kContiguousOnly,
  kInnerContiguous,
  kBlasStrided,
  kFullStride,
};

enum class StrideEventKind {
  kZeroCopyHit,
  kContiguousFallback,
  kLegacyOpFallback,
};

struct StrideOpStats {
  uint64_t zero_copy_hits = 0;
  uint64_t contiguous_fallbacks = 0;
  uint64_t legacy_fallbacks = 0;
  std::string last_fallback_reason;
};

class StrideCapabilityRegistry {
 public:
  static StrideCapabilityRegistry &Instance();

  void Register(Device::DeviceType device, const std::string &op_name,
                StrideSupportLevel level);
  StrideSupportLevel Query(Device::DeviceType device,
                           const std::string &op_name) const;

 private:
  StrideCapabilityRegistry() = default;

  using KeyT = std::pair<Device::DeviceType, std::string>;
  mutable std::mutex mutex_;
  std::map<KeyT, StrideSupportLevel> registry_;
};

class StrideFeedback {
 public:
  static StrideFeedback &Instance();

  void Record(Device::DeviceType device, const std::string &op_name,
              StrideEventKind kind, const std::string &reason = "");
  void Reset();
  std::string FormatSummary() const;
  StrideOpStats GetStats(Device::DeviceType device,
                         const std::string &op_name) const;

 private:
  StrideFeedback();
  ~StrideFeedback();

  using KeyT = std::pair<Device::DeviceType, std::string>;
  mutable std::mutex mutex_;
  std::map<KeyT, StrideOpStats> stats_;
  bool dump_on_exit_ = false;
};

// RAII guard for toggling zero-copy View/Stride mode.
// Default state is enabled unless INFINITRAIN_STRIDE_VIEW_ENABLE=0.
class StrideModeGuard {
 public:
  explicit StrideModeGuard(bool enabled);
  ~StrideModeGuard();

  StrideModeGuard(const StrideModeGuard &) = delete;
  StrideModeGuard &operator=(const StrideModeGuard &) = delete;

  static bool IsEnabled();

 private:
  bool prev_enabled_ = true;
};

// Centralized layout preparation boundary for Autograd / kernel entry points.
std::shared_ptr<Tensor> EnsureLayout(const std::string &op_name,
                                     const std::shared_ptr<Tensor> &tensor,
                                     StrideSupportLevel required_level);

}  // namespace utils
}  // namespace infini_train

#define REGISTER_STRIDE_CAPABILITY(device, op_name, level)                \
  [[maybe_unused]] static const bool CAT(                                 \
      infini_train_stride_cap_, CAT(op_name, CAT(_reg_, __COUNTER__))) =  \
      []() {                                                              \
        infini_train::utils::StrideCapabilityRegistry::Instance()         \
            .Register(device, #op_name, level);                           \
        return true;                                                      \
      }();
