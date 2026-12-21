#pragma once

#include <optional>
#include <string_view>

namespace infini_train {

namespace detail {
bool ParseLegacyViewsEnv(std::string_view value);
}  // namespace detail

// Setters update the current thread's active override, or the process default
// when no guard covers that setting.
class LayoutConfig {
 public:
  static void SetForceContiguous(bool enabled);
  static void ForceContiguous(bool enabled);
  static bool Forced();
  static void SetLegacyViews(bool enabled);
  static bool LegacyViews();

  // Set these environment flags before process startup, like
  // INFINITRAIN_STRIDE_VIEW. Individual 0/1 values override the default
  // selected by INFINITRAIN_PURE_LAYOUT_ABLATION.
  static bool CompactAutocastCE();
  static bool InPlaceActivationBackward();
  static bool EmbeddingAccumulate();
  static bool FusedRMSNorm();
};

// Guards nest in LIFO order and affect only the calling thread.
class LayoutConfigGuard {
 public:
  LayoutConfigGuard();
  LayoutConfigGuard(bool force_contiguous, bool legacy_views);
  ~LayoutConfigGuard();
  LayoutConfigGuard(const LayoutConfigGuard &) = delete;
  LayoutConfigGuard &operator=(const LayoutConfigGuard &) = delete;

 private:
  std::optional<bool> forced_, legacy_;
};

class ForceContiguousGuard {
 public:
  explicit ForceContiguousGuard(bool enabled = true);
  ~ForceContiguousGuard();
  ForceContiguousGuard(const ForceContiguousGuard &) = delete;
  ForceContiguousGuard &operator=(const ForceContiguousGuard &) = delete;

 private:
  std::optional<bool> forced_;
};

class LegacyViewsGuard {
 public:
  explicit LegacyViewsGuard(bool enabled = true);
  ~LegacyViewsGuard();
  LegacyViewsGuard(const LegacyViewsGuard &) = delete;
  LegacyViewsGuard &operator=(const LegacyViewsGuard &) = delete;

 private:
  std::optional<bool> legacy_;
};

}  // namespace infini_train
