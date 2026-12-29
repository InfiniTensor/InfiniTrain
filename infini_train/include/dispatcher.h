#pragma once

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {
class Tensor;

namespace stride {
using TensorPtr = std::shared_ptr<Tensor>;
using TensorList = std::vector<TensorPtr>;

template <class... Args>
void PreflightCuda(const std::string &, const Args &...) {}
void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &target);
void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &target, const TensorPtr &grad);

void PreflightCuda(const std::string &name, const TensorPtr &input,
                   const TensorPtr &grad, const std::vector<int64_t> &saved);

const Tensor *FirstNonContiguous(const TensorPtr &tensor, size_t min_rank = 0);
const Tensor *FirstNonContiguous(const TensorList &tensors,
                                 size_t min_rank = 0);
template <typename Arg>
const Tensor *FirstNonContiguous(const Arg &, size_t = 0) {
  return nullptr;
}

int64_t FlattenedStride(const Tensor &tensor, int end,
                        int64_t singleton_stride);
TensorPtr PrepareNormRows(const char *name, const TensorPtr &tensor,
                          int64_t &row_stride);
TensorPtr Copy(const Tensor &tensor);
TensorPtr PrepareCopySource(const TensorPtr &input, const TensorPtr &output);
void WriteBack(const TensorPtr &value, const TensorPtr &destination);
TensorPtr MaterializeInKernel(const std::string &name, const TensorPtr &tensor,
                              const std::string &reason);
TensorPtr Prepare(const TensorPtr &tensor);
TensorList Prepare(const TensorList &tensors);
template <typename Arg>
const Arg &Prepare(const Arg &arg) {
  return arg;
}
void Report(const std::string &name, const Tensor &tensor, bool writes);
}  // namespace stride

template <typename Arg>
using KernelArg =
    std::conditional_t<std::is_class_v<std::decay_t<Arg>>,
                       const std::decay_t<Arg> &, std::decay_t<Arg>>;

template <auto Kernel, typename Ret, typename... Args>
auto AdaptKernel(Ret (*)(Args...)) {
  return +[](KernelArg<Args>... args) -> Ret { return Kernel(args...); };
}

class KernelFunction {
 public:
  template <typename FuncT>
  explicit KernelFunction(FuncT &&func)
      : func_ptr_(reinterpret_cast<void *>(func)) {}

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(const ArgsT &...args) const {
#ifdef PROFILE_MODE
    const auto &ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    using FuncT = RetT (*)(KernelArg<ArgsT>...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    if constexpr (std::is_void_v<RetT>) {
      fn(args...);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return;
    } else {
      RetT ret = fn(args...);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return ret;
    }
  }

 private:
  void *func_ptr_ = nullptr;
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;
  bool HasStridedCopy(Device::DeviceType device) const;

  const KernelFunction &GetKernel(const KeyT &key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    key_to_kernel_map_.emplace(key, kernel);
    if (key.second == "StridedCopy")
      has_strided_copy_.at(static_cast<size_t>(key.first)) = true;
  }

  template <typename RetT, class... ArgsT>
  RetT Call(const KeyT &key, const ArgsT &...args) const {
    const Tensor *first = nullptr;
    if (((first = stride::FirstNonContiguous(args)) || ...) &&
        (!StrideFeedback::Instance().IsStrideAware(key) ||
         (key.first == Device::DeviceType::kCUDA && !std::is_void_v<RetT> &&
          key.second != "StridedCopy" &&
          (stride::FirstNonContiguous(args, 9) || ...)))) {
      if (key.first == Device::DeviceType::kCUDA)
        stride::PreflightCuda(key.second, args...);
      if constexpr (std::is_void_v<RetT>) {
        size_t index = 0;
        auto validate = [&](const auto &arg) {
          const auto *tensor = stride::FirstNonContiguous(arg);
          if (tensor && StrideFeedback::Instance().MayWrite(key, index)) {
            stride::Report(key.second, *tensor, true);
          }
          ++index;
        };
        (validate(args), ...);
      }
      stride::Report(key.second, *first, false);
      return GetKernel(key).Call<RetT>(stride::Prepare(args)...);
    }
    return GetKernel(key).Call<RetT>(args...);
  }

 private:
  std::array<bool, static_cast<size_t>(Device::DeviceType::kCount)>
      has_strided_copy_{};
  std::map<KeyT, KernelFunction> key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL(device, kernel_name, kernel_func)        \
  [[maybe_unused]] static const bool CAT(                        \
      infini_train_kernel_,                                      \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() { \
    infini_train::Dispatcher::Instance().Register(               \
        {device, #kernel_name},                                  \
        infini_train::AdaptKernel<kernel_func>(kernel_func));    \
    return true;                                                 \
  }();
