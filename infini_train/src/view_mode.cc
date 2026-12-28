#include "infini_train/include/view_mode.h"

#include <atomic>
#include <cstdlib>
#include <ostream>
#include <string_view>

#include "glog/logging.h"

namespace infini_train {
namespace {

ViewMode ModeFromEnvironment() {
  const char *value = std::getenv("INFINITRAIN_VIEW_MODE");
  if (value == nullptr || *value == '\0') {
    return ViewMode::kStrided;
  }
  const std::string_view text(value);
  if (text == "legacy") {
    return ViewMode::kLegacy;
  }
  if (text == "strided" || text == "view") {
    return ViewMode::kStrided;
  }
  LOG(FATAL) << "INFINITRAIN_VIEW_MODE must be 'legacy' or 'strided', got '"
             << text << "'";
  return ViewMode::kStrided;
}

std::atomic<int> &ModeStorage() {
  static std::atomic<int> mode{static_cast<int>(ModeFromEnvironment())};
  return mode;
}

thread_local std::optional<ViewMode> tls_view_mode_override;

}  // namespace

ViewMode GetViewMode() {
  if (tls_view_mode_override.has_value()) {
    return *tls_view_mode_override;
  }
  return static_cast<ViewMode>(ModeStorage().load(std::memory_order_relaxed));
}

void SetViewMode(ViewMode mode) {
  ModeStorage().store(static_cast<int>(mode), std::memory_order_relaxed);
}

bool IsStridedViewMode() { return GetViewMode() == ViewMode::kStrided; }

const char *ViewModeName(ViewMode mode) {
  return mode == ViewMode::kStrided ? "strided" : "legacy";
}

ViewModeGuard::ViewModeGuard(ViewMode mode)
    : previous_(tls_view_mode_override) {
  tls_view_mode_override = mode;
}

ViewModeGuard::~ViewModeGuard() { tls_view_mode_override = previous_; }

}  // namespace infini_train
