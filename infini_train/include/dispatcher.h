#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/device.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {
class Tensor;

enum class StridePath { kContiguous, kDirect, kMaterialized, kRejected };

struct StrideFeedback {
  std::string kernel;
  std::string reason;
  Device::DeviceType device;
  size_t operand;
  StridePath path;
  size_t count = 0;
  size_t materialized_bytes = 0;
  // Layout of the first operand seen in this group.
  std::string dtype;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  size_t storage_offset = 0;
};

std::vector<StrideFeedback> GetStrideFeedback();
bool ForceContiguousInputs();
void RecordStrideFeedback(const std::string &kernel, size_t operand,
                          const Tensor &tensor, StridePath path,
                          const char *reason);

// Policies follow argument positions, including non-Tensor arguments.
// Omitted positions require contiguous inputs. Kernel-managed operands
// perform their own fallback and record feedback at the point of use.
enum class OperandLayout {
  kContiguous,
  kStrided,
  kStridedFloat32,
  kGemm,
  kTypePromotion,
  // Kernel maps flat indices through coalesced size/stride metadata.
  kIndexed,
};

class KernelFunction {
 public:
  template <typename FuncT>
  KernelFunction(Device::DeviceType device, const std::string &name, FuncT func,
                 std::vector<core::TensorAccessMode> accesses = {},
                 std::span<const OperandLayout> layouts = {})
      : func_ptr_(reinterpret_cast<void *>(func)),
        device_(device),
        name_(name),
        accesses_(std::move(accesses)),
        layouts_(layouts) {}

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
    return CallImpl<RetT, ArgsT...>(std::index_sequence_for<ArgsT...>{},
                                    args...);
  }

  bool SupportsStridedWrite(size_t index, const Tensor &tensor) const;

 private:
  using TensorPtr = std::shared_ptr<Tensor>;
  using TensorList = std::vector<TensorPtr>;

  core::TensorAccessMode OperandAccess(size_t index) const;
  TensorPtr PrepareTensor(const TensorPtr &tensor, size_t index,
                          bool returns_value) const;
  TensorList PrepareTensors(const TensorList &tensors, size_t index,
                            bool returns_value) const;
  void FinishTensor(const TensorPtr &tensor, size_t index) const;
  void FinishTensors(const TensorList &tensors, size_t index) const;
  void TrackTensor(core::TensorAccessGuard &access, const TensorPtr &tensor,
                   size_t index) const;
  void TrackTensors(core::TensorAccessGuard &access, const TensorList &tensors,
                    size_t index) const;

  template <typename Arg>
  decltype(auto) PrepareArg(std::remove_reference_t<Arg> &arg, size_t index,
                            bool returns_value) const {
    using Value = std::remove_cvref_t<Arg>;
    constexpr bool mutable_ref = std::is_lvalue_reference_v<Arg> &&
                                 !std::is_const_v<std::remove_reference_t<Arg>>;
    if constexpr (std::is_same_v<Value, TensorPtr> && !mutable_ref) {
      return PrepareTensor(arg, index, returns_value);
    } else if constexpr (std::is_same_v<Value, TensorList> && !mutable_ref) {
      return PrepareTensors(arg, index, returns_value);
    } else {
      return (arg);
    }
  }

  template <typename Arg>
  void FinishArg(const Arg &arg, size_t index) const {
    if constexpr (std::is_same_v<Arg, TensorPtr>) {
      FinishTensor(arg, index);
    } else if constexpr (std::is_same_v<Arg, TensorList>) {
      FinishTensors(arg, index);
    }
  }

  template <typename Arg>
  void TrackArg(core::TensorAccessGuard &access, const Arg &arg,
                size_t index) const {
    if constexpr (std::is_same_v<Arg, TensorPtr>) {
      TrackTensor(access, arg, index);
    } else if constexpr (std::is_same_v<Arg, TensorList>) {
      TrackTensors(access, arg, index);
    }
  }

  template <typename RetT, typename... ArgsT, size_t... Index>
  RetT CallImpl(std::index_sequence<Index...>,
                std::remove_reference_t<ArgsT> &...args) const {
    constexpr bool returns_value = !std::is_void_v<RetT>;
    core::TensorAccessGuard access(name_);
    if (device_ == Device::DeviceType::kCUDA) {
      (TrackArg(access, args, Index), ...);
      access.Begin();
    }
    auto prepared =
        std::tuple<decltype(PrepareArg<ArgsT>(args, Index, returns_value))...>(
            PrepareArg<ArgsT>(args, Index, returns_value)...);
#ifdef PROFILE_MODE
    Profiler::Instance().StartRecord(name_, device_);
#endif

    using FuncT = RetT (*)(ArgsT...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    const auto finish = [&] {
      (FinishArg(std::get<Index>(prepared), Index), ...);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(name_, device_);
#endif
    };
    // Prepared tensors retain Storage until the launch has been registered,
    // including exceptions raised after a backend has enqueued some work.
    const auto invoke = [&]() -> RetT {
      try {
        return fn(InvokeArg<ArgsT>(std::get<Index>(prepared))...);
      } catch (...) {
        finish();
        throw;
      }
    };
    if constexpr (std::is_void_v<RetT>) {
      invoke();
      finish();
    } else {
      RetT ret = invoke();
      finish();
      return ret;
    }
  }

  template <typename Arg, typename Prepared>
  static decltype(auto) InvokeArg(Prepared &arg) {
    if constexpr (std::is_same_v<std::remove_cvref_t<Arg>, TensorPtr> ||
                  std::is_same_v<std::remove_cvref_t<Arg>, TensorList>) {
      return (arg);
    } else {
      return std::forward<Arg>(arg);
    }
  }

  void *func_ptr_ = nullptr;
  Device::DeviceType device_;
  std::string name_;
  std::vector<core::TensorAccessMode> accesses_;
  std::span<const OperandLayout> layouts_;
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;

  const KernelFunction &GetKernel(KeyT key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel,
                std::vector<core::TensorAccessMode> accesses = {}) {
    RegisterWithLayout<>(key, std::forward<FuncT>(kernel), std::move(accesses));
  }

  template <OperandLayout... Layouts, typename FuncT>
  void RegisterWithLayout(const KeyT &key, FuncT &&kernel,
                          std::vector<core::TensorAccessMode> accesses = {}) {
    // KernelFunction is copied on some hot paths. Share immutable metadata.
    static constexpr std::array<OperandLayout, sizeof...(Layouts)> layouts{
        Layouts...};
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    key_to_kernel_map_.try_emplace(key, key.first, key.second, kernel,
                                   std::move(accesses), layouts);
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyT key, ArgsT... args) const {
    const auto &kernel = this->GetKernel(key);
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  std::map<KeyT, KernelFunction> key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL_WITH_ACCESS(device, kernel_name, kernel_func, access, \
                                    ...)                                      \
  [[maybe_unused]] static const bool CAT(                                     \
      infini_train_kernel_,                                                   \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {              \
    infini_train::Dispatcher::Instance().RegisterWithLayout<__VA_ARGS__>(     \
        {device, #kernel_name}, kernel_func, access);                         \
    return true;                                                              \
  }();

#define REGISTER_KERNEL_WITH_LAYOUT(device, kernel_name, kernel_func, ...) \
  REGISTER_KERNEL_WITH_ACCESS(device, kernel_name, kernel_func, {}, __VA_ARGS__)

#define REGISTER_KERNEL(device, kernel_name, kernel_func) \
  REGISTER_KERNEL_WITH_LAYOUT(device, kernel_name, kernel_func)
