#pragma once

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
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class Tensor;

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

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;

  const KernelFunction &GetKernel(KeyT key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    key_to_kernel_map_.emplace(key, kernel);
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyT key, ArgsT... args) const {
    // Old external backends only accept dense kernel inputs. Transform the
    // local argument copies, never the saved tensors or in-place destinations.
    if constexpr (!std::is_void_v<RetT>) {
      if (key.first == Device::DeviceType::kPrivateUse1 &&
          !HasKernel({key.first, "StridedCopy"})) {
        (PrepareInput(key.second, args), ...);
      }
    }
    auto kernel = this->GetKernel(key);
#ifdef PROFILE_MODE
    SetProfileContext(key.second, key.first);
#endif
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  static void PrepareInput(const std::string &op,
                           std::shared_ptr<Tensor> &input);
  static void PrepareInput(const std::string &op,
                           std::vector<std::shared_ptr<Tensor>> &inputs);
  template <typename T>
  static void PrepareInput(const std::string &, T &) {}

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
