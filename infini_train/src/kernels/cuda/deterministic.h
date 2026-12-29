#pragma once

#include <cstdlib>
#include <string_view>

namespace infini_train::kernels::cuda {
// Select the FP32 vision path once per process, before the first training step.
inline bool DeterministicVision() {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_CUDA_DETERMINISTIC");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}
}  // namespace infini_train::kernels::cuda
