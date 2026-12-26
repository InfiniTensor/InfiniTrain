#pragma once

#ifndef USE_CUDA

namespace infini_train::detail {

bool InCompositeCopy() noexcept;

class ScopedCompositeCopyGuard {
 public:
  ScopedCompositeCopyGuard() noexcept;
  ~ScopedCompositeCopyGuard() noexcept;
  ScopedCompositeCopyGuard(const ScopedCompositeCopyGuard &) = delete;
  ScopedCompositeCopyGuard &operator=(const ScopedCompositeCopyGuard &) =
      delete;
};

}  // namespace infini_train::detail

#endif  // !USE_CUDA
