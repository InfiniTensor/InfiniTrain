#include "infini_train/include/dispatcher.h"

#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/string_utils.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasKernel(const KeyT &key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(const KeyT &key) const {
  CHECK(key_to_kernel_map_.contains(key))
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first)
      << (key.first == Device::DeviceType::kCUDA && key.second == "StridedCopy"
              ? " (CUDA 阶段 3 实现)"
              : "");
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return key_to_kernel_map_.at(key);
}

namespace stride {
const Tensor *FirstNonContiguous(const TensorPtr &tensor) {
  return tensor && !tensor->IsContiguous() ? tensor.get() : nullptr;
}

const Tensor *FirstNonContiguous(const TensorList &tensors) {
  for (const auto &tensor : tensors) {
    if (auto *first = FirstNonContiguous(tensor)) return first;
  }
  return nullptr;
}

TensorPtr Copy(const Tensor &tensor) {
  CHECK(Dispatcher::Instance().HasKernel(
      {tensor.GetDevice().type(), "StridedCopy"}))
      << "StridedCopy: CUDA 阶段 3 实现";
  return Dispatcher::Instance().GetKernel({tensor.GetDevice().type(), "StridedCopy"})
      .Call<TensorPtr>(tensor.Detach());
}

TensorPtr Prepare(const TensorPtr &tensor) {
  return FirstNonContiguous(tensor) ? Copy(*tensor) : tensor;
}

TensorList Prepare(const TensorList &tensors) {
  TensorList result;
  result.reserve(tensors.size());
  for (const auto &tensor : tensors) result.push_back(Prepare(tensor));
  return result;
}

void Report(const std::string &name, const Tensor &tensor, bool writes) {
  if (writes) {
    LOG(FATAL) << name << " cannot write a non-contiguous tensor: dims="
               << utils::DimsToString(tensor.Dims())
               << " strides=" << utils::DimsToString(tensor.Strides());
  }
  StrideFeedback::Instance().RecordFallback(name, "non-contiguous input",
                                            tensor.Dims(), tensor.Strides());
}
}  // namespace stride

}  // namespace infini_train
