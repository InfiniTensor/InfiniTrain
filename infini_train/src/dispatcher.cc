#include "infini_train/include/dispatcher.h"

#include <stddef.h>

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

const KernelFunction *Dispatcher::FindKernel(KeyView key) const {
  const auto index = static_cast<size_t>(key.first);
  if (index >= key_to_kernel_map_.size()) return nullptr;
  const auto &kernels = key_to_kernel_map_[index];
  const auto it = kernels.find(key.second);
  return it == kernels.end() ? nullptr : &it->second;
}

bool Dispatcher::HasKernel(KeyView key) const {
  return FindKernel(key) != nullptr;
}

const KernelFunction &Dispatcher::GetKernel(KeyView key) const {
  const auto *kernel = FindKernel(key);
  CHECK(kernel) << "Kernel not found: " << key.second
                << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(std::string(key.second), key.first);
#endif
  return *kernel;
}

}  // namespace infini_train
