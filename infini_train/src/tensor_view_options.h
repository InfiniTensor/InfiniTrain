#pragma once

#include <cstdlib>
#include <string_view>

namespace infini_train::view_options {

// Cache each option on first use so A/B runs can set it before touching that
// path. Device-specific memory pool settings belong to the CUDA runtime.
// An unset optimization allows the fast path. Explicit overrides retain
// the original 1-only convention. Each caller still checks eligibility.
inline bool OptimizationEnabled(const char *name, bool default_enabled = true) {
  const auto *value = std::getenv(name);
  return value ? std::string_view(value) == "1" : default_enabled;
}

inline bool ReuseFirstGrad() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_REUSE_FIRST_GRAD");
  return enabled;
}

inline bool ReuseLinearGradCast() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_REUSE_LINEAR_GRAD_CAST");
  return enabled;
}

inline bool CoalesceCastDims() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_CAST_COALESCE_DIMS");
  return enabled;
}

inline bool StridedAdd() {
  static const bool enabled = OptimizationEnabled("INFINITRAIN_STRIDED_ADD");
  return enabled;
}

inline bool CopyByWidth() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_STRIDED_COPY_BY_WIDTH");
  return enabled;
}

inline bool FuseRoPE() {
  static const bool enabled = OptimizationEnabled("INFINITRAIN_FUSED_ROPE");
  return enabled;
}

inline bool FuseQkvSplit() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_FUSED_QKV_SPLIT");
  return enabled;
}

// Experimental paths remain opt-in until validated on the target GPU.
inline bool ReuseMatmulGradCast() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_REUSE_MATMUL_GRAD_CAST", false);
  return enabled;
}

inline bool RepeatRows() {
  static const bool enabled =
      OptimizationEnabled("INFINITRAIN_REPEAT_ROWS", false);
  return enabled;
}

// Diagnostics and reference execution.
inline bool TraceFirstGrad() {
  static const bool enabled = [] {
    const auto *value = std::getenv("INFINITRAIN_TRACE_FIRST_GRAD");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

inline bool StrideFeedback() {
  // Preserve the original convention: every set value except "0" enables it.
  static const bool enabled = [] {
    const auto *value = std::getenv("INFINITRAIN_STRIDE_FEEDBACK");
    return value && std::string_view(value) != "0";
  }();
  return enabled;
}

inline bool ForceContiguous() {
  static const bool force = [] {
    const auto *mode = std::getenv("INFINITRAIN_STRIDE_MODE");
    return mode && std::string_view(mode) == "force_contiguous";
  }();
  return force;
}

}  // namespace infini_train::view_options
