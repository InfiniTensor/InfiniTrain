#include "infini_train/include/layout_config.h"

#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace infini_train {

bool detail::ParseLegacyViewsEnv(std::string_view value) {
  return value == "0";
}

namespace {

bool InitialLegacyViews() {
  const char *env = std::getenv("INFINITRAIN_STRIDE_VIEW");
  return env && detail::ParseLegacyViewsEnv(env);
}

bool EnvFlag(const char *name, bool fallback) {
  if (const char *value = std::getenv(name)) {
    if (std::string_view(value) == "0") return false;
    if (std::string_view(value) == "1") return true;
  }
  return fallback;
}

const bool kEnableNonViewOptimizations =
    !EnvFlag("INFINITRAIN_PURE_LAYOUT_ABLATION", false);

std::atomic<bool> forced{false};
std::atomic<bool> legacy{InitialLegacyViews()};
thread_local std::optional<bool> forced_override;
thread_local std::optional<bool> legacy_override;

}  // namespace

void LayoutConfig::SetForceContiguous(bool enabled) {
  if (forced_override) {
    forced_override = enabled;
  } else {
    forced.store(enabled, std::memory_order_relaxed);
  }
}

void LayoutConfig::ForceContiguous(bool enabled) {
  SetForceContiguous(enabled);
}

bool LayoutConfig::Forced() {
  if (forced_override) {
    return *forced_override;
  }
  return forced.load(std::memory_order_relaxed);
}

void LayoutConfig::SetLegacyViews(bool enabled) {
  if (legacy_override) {
    legacy_override = enabled;
  } else {
    legacy.store(enabled, std::memory_order_relaxed);
  }
}

bool LayoutConfig::LegacyViews() {
  if (legacy_override) {
    return *legacy_override;
  }
  return legacy.load(std::memory_order_relaxed);
}

bool LayoutConfig::CompactAutocastCE() {
  static const bool enabled =
      EnvFlag("INFINITRAIN_COMPACT_AUTOCAST_CE", kEnableNonViewOptimizations);
  return enabled;
}

bool LayoutConfig::InPlaceActivationBackward() {
  static const bool enabled =
      EnvFlag("INFINITRAIN_INPLACE_ACT_BACKWARD", kEnableNonViewOptimizations);
  return enabled;
}

bool LayoutConfig::EmbeddingAccumulate() {
  static const bool enabled =
      EnvFlag("INFINITRAIN_EMBEDDING_ACCUMULATE", kEnableNonViewOptimizations);
  return enabled;
}

bool LayoutConfig::FusedRMSNorm() {
  static const bool enabled =
      EnvFlag("INFINITRAIN_FUSED_RMSNORM", kEnableNonViewOptimizations);
  return enabled;
}

LayoutConfigGuard::LayoutConfigGuard()
    : LayoutConfigGuard(LayoutConfig::Forced(), LayoutConfig::LegacyViews()) {}

LayoutConfigGuard::LayoutConfigGuard(bool force_contiguous, bool legacy_views)
    : forced_(forced_override), legacy_(legacy_override) {
  forced_override = force_contiguous;
  legacy_override = legacy_views;
}

LayoutConfigGuard::~LayoutConfigGuard() {
  legacy_override = legacy_;
  forced_override = forced_;
}

ForceContiguousGuard::ForceContiguousGuard(bool enabled)
    : forced_(forced_override) {
  forced_override = enabled;
}

ForceContiguousGuard::~ForceContiguousGuard() { forced_override = forced_; }

LegacyViewsGuard::LegacyViewsGuard(bool enabled) : legacy_(legacy_override) {
  legacy_override = enabled;
}

LegacyViewsGuard::~LegacyViewsGuard() { legacy_override = legacy_; }

}  // namespace infini_train
