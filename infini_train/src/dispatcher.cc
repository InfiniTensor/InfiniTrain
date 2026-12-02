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
      << " on device: " << static_cast<int>(key.first);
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
  return Dispatcher::Instance()
      .GetKernel({tensor.GetDevice().type(), "StridedCopy"})
      .Call<TensorPtr>(tensor.Detach());
}

TensorPtr MaterializeInKernel(const std::string &name, const TensorPtr &tensor,
                              const std::string &reason) {
  StrideFeedback::Instance().RecordFallback(name, reason, tensor->Dims(),
                                            tensor->Strides());
  return tensor->Contiguous();
}

int64_t FlattenedStride(const Tensor &tensor, int end,
                        int64_t singleton_stride) {
  int64_t step = -1;
  int64_t count = 1;
  for (int axis = end - 1; axis >= 0; --axis) {
    if (tensor.Dims()[axis] <= 1) continue;
    if (step < 0) step = tensor.Strides()[axis];
    if (tensor.Strides()[axis] != step * count) return -1;
    count *= tensor.Dims()[axis];
  }
  return step < 0 ? singleton_stride : step;
}
TensorPtr PrepareNormRows(const char *name, const TensorPtr &tensor,
                          int64_t &row_stride) {
  const auto &dims = tensor->Dims();
  row_stride = dims.back();
  if (tensor->IsContiguous()) return tensor;
  if (tensor->Strides().back() == 1) {
    row_stride = FlattenedStride(*tensor, static_cast<int>(dims.size()) - 1,
                                 dims.back());
    if (row_stride >= 0) return tensor;
  }
  row_stride = dims.back();
  return MaterializeInKernel(name, tensor, "non-affine normalization rows");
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
