#pragma once

#include <stddef.h>

#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class Tensor;
class KernelLayoutArguments {
 public:
  explicit KernelLayoutArguments(std::string_view name) : name_(name) {}
  template <class T>
  void Prepare(T &, size_t) {}
  void Prepare(std::shared_ptr<Tensor> &tensor, size_t position);
  void Prepare(std::vector<std::shared_ptr<Tensor>> &tensors, size_t position);
  void WriteBack();

 private:
  std::string_view name_;
  std::vector<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>
      outputs_;
};

class KernelFunction {
 public:
  template <typename FuncT>
  explicit KernelFunction(FuncT &&func)
      : func_ptr_(reinterpret_cast<void *>(func)) {}

  void SetName(std::string_view name);

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
#ifdef PROFILE_MODE
    const auto &ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    KernelLayoutArguments layout(name_);
    size_t position = 0;
    (layout.Prepare(args, position++), ...);
    using FuncT = RetT (*)(ArgsT...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    if constexpr (std::is_void_v<RetT>) {
      fn(std::forward<ArgsT>(args)...);
      layout.WriteBack();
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
  std::string_view name_;  // References the immutable dispatcher map key.
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;

  const KernelFunction &GetKernel(KeyT key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    auto entry = key_to_kernel_map_.emplace(key, kernel).first;
    entry->second.SetName(entry->first.second);
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyT key, ArgsT... args) const {
    const auto &kernel = this->GetKernel(key);
#ifdef PROFILE_MODE
    SetProfileContext(key.second, key.first);
#endif
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  std::map<KeyT, KernelFunction> key_to_kernel_map_;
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
