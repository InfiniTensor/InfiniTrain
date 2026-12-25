#include <stddef.h>
#pragma once

#include <map>
#include <ostream>
#include <string>
#include <type_traits>  // IWYU pragma: keep
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#include "infini_train/include/kernel_layout.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class KernelFunction {
 public:
  template <typename FuncT>
  explicit KernelFunction(FuncT &&func, const std::string &name = "",
                          bool supports_strides = false)
      : func_ptr_(reinterpret_cast<void *>(func)),
        name_(name),
        supports_strides_(supports_strides) {}

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
#ifdef PROFILE_MODE
    const auto ctx = GetProfileContext();
#endif
    KernelLayoutGuard layout(name_, supports_strides_);
    size_t argument = 0;
    (layout.Prepare(argument++, args), ...);
#ifdef PROFILE_MODE
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    using FuncT = RetT (*)(ArgsT...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    if constexpr (std::is_void_v<RetT>) {
      fn(std::forward<ArgsT>(args)...);
      layout.Commit();
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return;
    } else {
      RetT ret = fn(std::forward<ArgsT>(args)...);
      layout.Commit();
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return ret;
    }
  }

 private:
  void *func_ptr_ = nullptr;
  std::string name_;
  bool supports_strides_ = false;
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;

  const KernelFunction &GetKernel(KeyT key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel,
                bool supports_strides = false) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    key_to_kernel_map_.emplace(
        key, KernelFunction(std::forward<FuncT>(kernel), key.second,
                            supports_strides));
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyT key, ArgsT... args) const {
    auto kernel = this->GetKernel(key);
#ifdef PROFILE_MODE
    SetProfileContext(key.second, key.first);
#endif
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  std::map<KeyT, KernelFunction> key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL_LAYOUT(device, kernel_name, kernel_func, strided) \
  [[maybe_unused]] static const bool CAT(                                 \
      infini_train_kernel_,                                               \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {          \
    infini_train::Dispatcher::Instance().Register({device, #kernel_name}, \
                                                  kernel_func, strided);  \
    return true;                                                          \
  }();

#define REGISTER_KERNEL(device, kernel_name, kernel_func) \
  REGISTER_KERNEL_LAYOUT(device, kernel_name, kernel_func, false)
#define REGISTER_STRIDED_KERNEL(device, kernel_name, kernel_func) \
  REGISTER_KERNEL_LAYOUT(device, kernel_name, kernel_func, true)
