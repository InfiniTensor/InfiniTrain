#pragma once

#include <cstdlib>
#include <string_view>

namespace infini_train::autograd {

// Each call site caches its own setting on first use. An explicit "0"
// disables the optional CUDA path independently of the thread's view mode.
inline bool ReadCudaOption(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr || std::string_view(value) != "0";
}

}  // namespace infini_train::autograd
