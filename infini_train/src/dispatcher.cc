#include "infini_train/include/dispatcher.h"

#include <algorithm>
#include <numeric>
#include <unordered_set>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/string_utils.h"

#include "infini_train/src/kernels/cuda/common/launch.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasStridedCopy(Device::DeviceType device) const {
  return has_strided_copy_.at(static_cast<size_t>(device));
}

bool Dispatcher::HasKernel(const KeyT &key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(const KeyT &key) const {
  const auto it = key_to_kernel_map_.find(key);
  CHECK(it != key_to_kernel_map_.end())
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return it->second;
}

namespace stride {
void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &target) {
  if (name == "CrossEntropyForward")
    kernels::cuda::CheckedCrossEntropyShape(*input, *target);
  else if (name == "MatmulForward" || name == "AttentionMatmulForward")
    kernels::cuda::CheckedMatmulShape(*input, *target,
                                      kernels::cuda::MatmulOp::kForward, {},
                                      name == "AttentionMatmulForward");
}

void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &target, const TensorPtr &grad) {
  if (name == "CrossEntropyBackward")
    kernels::cuda::CheckedCrossEntropyShape(*input, *target, grad.get());
}

void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &grad, const std::vector<int64_t> &saved) {
  using kernels::cuda::MatmulOp;
  if (name == "MatmulBackwardInput")
    kernels::cuda::CheckedMatmulShape(*input, *grad, MatmulOp::kBackwardInput,
                                      saved);
  else if (name == "MatmulBackwardOther" ||
           name == "AttentionMatmulBackwardOther")
    kernels::cuda::CheckedMatmulShape(*input, *grad, MatmulOp::kBackwardOther,
                                      saved,
                                      name == "AttentionMatmulBackwardOther");
}

const Tensor *FirstNonContiguous(const TensorPtr &tensor, size_t min_rank) {
  return tensor && !tensor->IsContiguous() && tensor->Dims().size() >= min_rank
             ? tensor.get()
             : nullptr;
}

const Tensor *FirstNonContiguous(const TensorList &tensors, size_t min_rank) {
  for (const auto &tensor : tensors) {
    if (auto *first = FirstNonContiguous(tensor, min_rank)) return first;
  }
  return nullptr;
}

TensorPtr Copy(const Tensor &tensor) {
  const auto device = tensor.GetDevice();
  if (!Dispatcher::Instance().HasStridedCopy(device.type())) {
    StrideFeedback::Instance().RecordFallback("HostStridedCopy",
                                              "missing device kernel",
                                              tensor.Dims(), tensor.Strides());
    if (!tensor.NumElements())
      return std::make_shared<Tensor>(tensor.Dims(), tensor.Dtype(), device);
    int64_t span = 1;
    for (size_t axis = 0; axis < tensor.Dims().size(); ++axis)
      span += (tensor.Dims()[axis] - 1) * tensor.Strides()[axis];
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto host =
        tensor.AsStrided({span}, {1}, tensor.StorageOffset())->To(Device());
    impl->SynchronizeStream(impl->GetStream(device));
    auto packed = Dispatcher::Instance()
                      .GetKernel({Device::DeviceType::kCPU, "StridedCopy"})
                      .Call<TensorPtr>(
                          host.AsStrided(tensor.Dims(), tensor.Strides(), 0));
    auto result = std::make_shared<Tensor>(packed->To(device));
    impl->SynchronizeStream(impl->GetStream(device));
    return result;
  }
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

static bool HasUniqueOffsets(const Tensor &output) {
  const auto &dims = output.Dims();
  const auto &strides = output.Strides();
  std::unordered_set<size_t> offsets;
  for (size_t index = 0; index < output.NumElements(); ++index) {
    size_t remaining = index;
    size_t offset = 0;
    for (size_t axis = dims.size(); axis-- > 0;) {
      offset += remaining % dims[axis] * strides[axis];
      remaining /= dims[axis];
    }
    if (!offsets.insert(offset).second) return false;
  }
  return true;
}

TensorPtr PrepareCopySource(const TensorPtr &input, const TensorPtr &output) {
  if (output->IsContiguous() && !input->SharesStorage(*output)) return input;
  const auto &dims = output->Dims();
  const auto &strides = output->Strides();
  std::vector<size_t> axes;
  for (size_t axis = 0; axis < dims.size(); ++axis)
    if (dims[axis] > 1) axes.push_back(axis);
  std::sort(axes.begin(), axes.end(), [&](size_t left, size_t right) {
    return strides[left] < strides[right];
  });
  size_t span = 1;
  for (auto axis : axes) {
    if (static_cast<size_t>(strides[axis]) < span) {
      const auto first = axes.front();
      CHECK_GT(strides[first], 0) << "overlapping copy destination";
      if (axes.size() > 2) {
        CHECK(HasUniqueOffsets(*output)) << "overlapping copy destination";
        break;
      }
      const auto divisor = std::gcd(strides[first], strides[axis]);
      CHECK(strides[axis] / divisor >= dims[first] ||
            strides[first] / divisor >= dims[axis])
          << "overlapping copy destination";
      break;
    }
    span += static_cast<size_t>(dims[axis] - 1) * strides[axis];
  }
  return input->SharesStorage(*output) ? Copy(*input) : input;
}

void WriteBack(const TensorPtr &value, const TensorPtr &destination) {
  if (value.get() == destination.get()) return;
  if (destination->IsContiguous()) {
    destination->CopyFrom(value);
    return;
  }
  const auto device = destination->GetDevice();
  if (!Dispatcher::Instance().HasStridedCopy(device.type())) {
    // Copy() above falls back to the host when the backend registers no
    // strided kernel; without the same for the write direction the GetKernel
    // below aborts. Pull the destination's storage span over, scatter into it
    // with the CPU kernel, then push the span back. Both reads happen before
    // the write, so a value aliasing the destination is still safe.
    StrideFeedback::Instance().RecordFallback(
        "HostStridedCopyInto", "missing device kernel", destination->Dims(),
        destination->Strides());
    if (!destination->NumElements()) return;
    int64_t span = 1;
    for (size_t axis = 0; axis < destination->Dims().size(); ++axis)
      span += (destination->Dims()[axis] - 1) * destination->Strides()[axis];
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto storage =
        destination->AsStrided({span}, {1}, destination->StorageOffset());
    auto host = std::make_shared<Tensor>(storage->To(Device()));
    auto source =
        std::make_shared<Tensor>(value->Detach()->Contiguous()->To(Device()));
    impl->SynchronizeStream(impl->GetStream(device));
    Dispatcher::Instance()
        .GetKernel({Device::DeviceType::kCPU, "StridedCopyInto"})
        .Call<void>(source, host->AsStrided(destination->Dims(),
                                            destination->Strides(), 0));
    storage->CopyFrom(*host);
    impl->SynchronizeStream(impl->GetStream(device));
    return;
  }
  destination->BumpVersion();
  Dispatcher::Instance()
      .GetKernel({device.type(), "StridedCopyInto"})
      .Call<void>(value, destination);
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
