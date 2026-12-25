#include "infini_train/include/dispatcher.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

const std::string *KernelFunction::name() const {
  return key_ ? &key_->second : nullptr;
}

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasKernel(KeyView key) const {
  return key_to_kernel_map_.find(key) != key_to_kernel_map_.end();
}

const KernelFunction &Dispatcher::GetKernel(KeyView key) const {
  const auto it = key_to_kernel_map_.find(key);
  CHECK(it != key_to_kernel_map_.end())
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(it->first.second, it->first.first);
#endif
  return it->second;
}

}  // namespace infini_train
