#include "infini_train/include/dispatcher.h"

#include <algorithm>
#include <utility>

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {
namespace {
enum class LayoutAccess { kDirect, kReadOnly, kReadWrite };

// Positions refer to the registered provider signature. Unlisted tensor
// arguments are read-only and require a contiguous buffer.
LayoutAccess ArgumentAccess(std::string_view name, size_t position) {
  if (name == "LayerNormStridedForward" && position == 0)
    return LayoutAccess::kDirect;
  if (name == "LayerNormStridedBackward" && (position == 0 || position == 5))
    return LayoutAccess::kDirect;
  if (name == "AccumulateGrad" && position == 2)  // gradient, rate, target
    return LayoutAccess::kReadWrite;
  if (name == "AdamAccumulateGrad" && position >= 1 && position <= 3)
    return LayoutAccess::kReadWrite;  // parameter, first and second moments
  if (name == "Fill" && position == 0) return LayoutAccess::kReadWrite;
  return LayoutAccess::kReadOnly;
}
}  // namespace

void KernelFunction::SetName(std::string_view name) { name_ = name; }

KernelLayoutArguments::KernelLayoutArguments(std::string_view name)
    : name_(name) {}

void KernelLayoutArguments::Prepare(std::shared_ptr<Tensor> &tensor,
                                    size_t position) {
  if (!tensor || tensor->IsContiguous()) return;
  const auto access = ArgumentAccess(name_, position);
  if (access == LayoutAccess::kDirect) return;

  layout::Report(name_, *tensor,
                 "materialize: kernel requires contiguous input");
  auto packed = tensor->DenseCopy();
  if (access == LayoutAccess::kReadWrite) {
    outputs_.push_back({tensor, packed});
  }
  tensor = std::move(packed);
}

void KernelLayoutArguments::Prepare(
    std::vector<std::shared_ptr<Tensor>> &tensors, size_t position) {
  for (auto &tensor : tensors) Prepare(tensor, position);
}

void KernelLayoutArguments::WriteBack() {
  for (const auto &[destination, packed] : outputs_) {
    layout::Report(name_, *destination, "write back materialized output");
    destination->CopyFrom(*packed);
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
  // Resolve the optional variant before moving the key to the provider.
  // A variant still requires a registered default for fallback and profiling.
  const auto variant = layout_variants_.find(key);
  const auto &provider = GetDefaultKernel(std::move(key));
  return variant == layout_variants_.end() ? provider : variant->second;
}

const KernelFunction &Dispatcher::GetDefaultKernel(KeyT key) const {
  const auto entry = key_to_kernel_map_.find(key);
  CHECK(entry != key_to_kernel_map_.end())
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return entry->second;
}

}  // namespace infini_train
