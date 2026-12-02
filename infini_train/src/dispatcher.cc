#include "infini_train/include/dispatcher.h"

#include <algorithm>

#include "infini_train/include/tensor.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "infini_train/include/tensor_layout.h"

namespace infini_train {
void KernelFunction::SetName(std::string_view name) { name_ = name; }

void KernelLayoutArguments::Prepare(std::shared_ptr<Tensor> &t, size_t pos) {
  if (!t || t->IsContiguous() ||
      (name_ == "LayerNormStridedForward" && pos == 0))
    return;
  layout::Report(name_, *t, "materialize: kernel requires contiguous input");
  auto packed = t->DenseCopy();
  if ((name_ == "AccumulateGrad" && pos == 2) ||
      (name_ == "AdamAccumulateGrad" && pos >= 1 && pos <= 3) ||
      (name_ == "Fill" && pos == 0)) {
    outputs_.emplace_back(t, packed);
  }
  t = std::move(packed);
}
void KernelLayoutArguments::Prepare(std::vector<std::shared_ptr<Tensor>> &ts,
                                    size_t pos) {
  for (auto &t : ts) Prepare(t, pos);
}
void KernelLayoutArguments::WriteBack() {
  for (const auto &[dst, packed] : outputs_) {
    layout::Report(name_, *dst, "write back materialized output");
    dst->CopyFrom(*packed);
  }
}

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasKernel(const KeyT &key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(KeyT key) const {
  CHECK(key_to_kernel_map_.contains(key))
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return key_to_kernel_map_.at(key);
}

}  // namespace infini_train
