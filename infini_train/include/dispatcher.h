#pragma once

#include <stddef.h>

#include <array>
#include <functional>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>  // IWYU pragma: keep
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class KernelFunction {
 public:
  template <typename FuncT>
  explicit KernelFunction(FuncT &&func)
      : func_ptr_(reinterpret_cast<void *>(func)) {}

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
#ifdef PROFILE_MODE
    const auto &ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    using FuncT = RetT (*)(ArgsT...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    if constexpr (std::is_void_v<RetT>) {
      fn(std::forward<ArgsT>(args)...);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return;
    } else {
      RetT ret = fn(std::forward<ArgsT>(args)...);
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

  using KeyView = std::pair<Device::DeviceType, std::string_view>;

  static Dispatcher &Instance();
  const KernelFunction *FindKernel(KeyView key) const;

  bool HasKernel(KeyView key) const;

  const KernelFunction &GetKernel(KeyView key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel) {
    auto &kernels = key_to_kernel_map_.at(static_cast<size_t>(key.first));
    CHECK(kernels.try_emplace(key.second, kernel).second)
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyView key, ArgsT... args) const {
    const auto &kernel = this->GetKernel(key);
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  // Index the fixed backend set once. Only the registered names own strings.
  using Kernels = std::map<std::string, KernelFunction, std::less<>>;
  std::array<Kernels, static_cast<size_t>(Device::DeviceType::kCount)>
      key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL(device, kernel_name, kernel_func)                 \
  [[maybe_unused]] static const bool CAT(                                 \
      infini_train_kernel_,                                               \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {          \
    infini_train::Dispatcher::Instance().Register({device, #kernel_name}, \
                                                  kernel_func);           \
    return true;                                                          \
  }();
