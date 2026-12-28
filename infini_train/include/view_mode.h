#pragma once

#include <optional>

namespace infini_train {

// Selects how view-like tensor operations behave.
//
//   kLegacy  : Slice, Transpose and Split use the original copy kernels.
//              View and Contiguous on contiguous inputs use NoOp aliases.
//   kStrided : Compatible operations return views. Contiguous on a dense
//              row-major input returns the input itself.
//
// Narrow, Permute, Reshape, Expand, Chunk, SplitWithSizes and Unbind, and the
// kernel layout guard, are available in both modes. An incompatible Reshape
// or Flatten materializes a contiguous copy.
//
// The process default comes from the environment variable
// INFINITRAIN_VIEW_MODE ("strided" | "legacy"), read once on first access and
// defaulting to "strided". Setting INFINITRAIN_VIEW_MODE=legacy restores the
// original copying kernel paths for rollback and A/B verification.
enum class ViewMode { kLegacy = 0, kStrided = 1 };

ViewMode GetViewMode();
void SetViewMode(ViewMode mode);
bool IsStridedViewMode();
const char *ViewModeName(ViewMode mode);

// RAII helper for tests and scoped experiments. Overrides the mode on the
// calling thread without affecting concurrent threads.
class ViewModeGuard {
 public:
  explicit ViewModeGuard(ViewMode mode);
  ~ViewModeGuard();

  ViewModeGuard(const ViewModeGuard &) = delete;
  ViewModeGuard &operator=(const ViewModeGuard &) = delete;

 private:
  std::optional<ViewMode> previous_;
};

}  // namespace infini_train
