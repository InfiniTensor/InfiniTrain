#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>  // IWYU pragma: keep
#include <typeindex>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#include "infini_train/include/kernel_layout_guard.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

namespace detail {

// Extracts the return type and exact parameter types of a function pointer and
// builds a type-safe invocation thunk that calls the original function pointer
// through its exact registered type (avoiding UB under [expr.call]/6 when
// registered parameters use const& while Call() passes decayed values).
template <typename RetT, typename... DecayedArgsT>
const void *SignatureTag() noexcept {
  static constexpr char kTag = 0;
  return &kTag;
}

template <typename FnPtrT>
struct KernelTraits;

template <typename RetT, typename... ParamsT>
struct KernelTraits<RetT (*)(ParamsT...)> {
  static void Invoke(void *raw_fn, void *ret_opt, void *const *args) {
    InvokeImpl(raw_fn, ret_opt, args, std::index_sequence_for<ParamsT...>{});
  }

  template <size_t... I>
  static void InvokeImpl(void *raw_fn, void *ret_opt, void *const *args,
                         std::index_sequence<I...>) {
    auto typed_fn = reinterpret_cast<RetT (*)(ParamsT...)>(raw_fn);
    if constexpr (std::is_void_v<RetT>) {
      typed_fn(*static_cast<std::decay_t<ParamsT> *>(args[I])...);
    } else {
      static_cast<std::optional<RetT> *>(ret_opt)->emplace(
          typed_fn(*static_cast<std::decay_t<ParamsT> *>(args[I])...));
    }
  }

  static const void *Signature() noexcept {
    return SignatureTag<RetT, std::decay_t<ParamsT>...>();
  }

  static std::type_index ReturnType() { return std::type_index(typeid(RetT)); }

  static std::pair<const std::type_index *, size_t> ArgTypes() {
    if constexpr (sizeof...(ParamsT) == 0) {
      return {nullptr, 0};
    } else {
      static const std::type_index types[sizeof...(ParamsT)] = {
          std::type_index(typeid(std::decay_t<ParamsT>))...};
      return {types, sizeof...(ParamsT)};
    }
  }
};

template <typename T>
struct IsTensorArg : std::false_type {};
template <>
struct IsTensorArg<std::shared_ptr<Tensor>> : std::true_type {};
template <>
struct IsTensorArg<std::vector<std::shared_ptr<Tensor>>> : std::true_type {};

template <typename T>
struct IsTensorVectorArg : std::false_type {};
template <>
struct IsTensorVectorArg<std::vector<std::shared_ptr<Tensor>>>
    : std::true_type {};

}  // namespace detail

class KernelFunction {
 public:
  using InvokerT = void (*)(void *, void *, void *const *);

  template <typename FuncT>
  explicit KernelFunction(FuncT &&func) {
    using FnPtrT = std::decay_t<FuncT>;
    static_assert(std::is_pointer_v<FnPtrT> &&
                      std::is_function_v<std::remove_pointer_t<FnPtrT>>,
                  "KernelFunction requires a function pointer");
    func_ptr_ = reinterpret_cast<void *>(static_cast<FnPtrT>(func));
    invoker_ = &detail::KernelTraits<FnPtrT>::Invoke;
    sig_tag_ = detail::KernelTraits<FnPtrT>::Signature();
    ret_type_ = detail::KernelTraits<FnPtrT>::ReturnType();
    const auto [types_data, types_size] =
        detail::KernelTraits<FnPtrT>::ArgTypes();
    arg_types_data_ = types_data;
    arg_types_size_ = types_size;
  }

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
    CheckSignature<RetT, ArgsT...>();
#ifdef PROFILE_MODE
    // Establish the registered kernel's own profile context (fixing cached
    // GetKernel().Call after an intervening lookup) and save a copy in case
    // pre-dispatch materialization launches nested kernels.
    if (key_ != nullptr) {
      SetProfileContext(key_->second, key_->first);
    }
    const ProfileContext saved_ctx = GetProfileContext();
#endif
    const Device::DeviceType dev_type =
        key_ ? key_->first : Device::DeviceType::kCPU;

    constexpr bool kHasTensorArgs =
        (detail::IsTensorArg<std::decay_t<ArgsT>>::value || ...);
    constexpr bool kHasTensorVectorArgs =
        (detail::IsTensorVectorArg<std::decay_t<ArgsT>>::value || ...);
    constexpr size_t kNumSingleTensors =
        (0u + ... +
         (std::is_same_v<std::decay_t<ArgsT>, std::shared_ptr<Tensor>> ? 1u
                                                                       : 0u));

    if constexpr (!kHasTensorArgs) {
      if (!guard_profile_.sync_after_call) {
        return InvokeDirect<RetT>(args...);
      }
    } else if constexpr (!std::is_void_v<RetT> && !kHasTensorVectorArgs) {
      if (!guard_profile_.sync_after_call &&
          !guard_profile_.is_add_sub_backward &&
          !guard_profile_.cpu_fp32_only &&
          !guard_profile_.check_uniform_numel) {
        const std::shared_ptr<Tensor> *tensor_ptrs[kNumSingleTensors];
        size_t tensor_idx = 0;
        auto collect = [&](const auto &arg) {
          if constexpr (std::is_same_v<std::decay_t<decltype(arg)>,
                                       std::shared_ptr<Tensor>>) {
            tensor_ptrs[tensor_idx++] = &arg;
          }
        };
        (collect(args), ...);
        if (kernel_guard::CheckFastContiguousTensors(
                key_ != nullptr, dev_type, guard_profile_.check_uniform_dtype,
                guard_profile_.reject_empty_operands, tensor_ptrs,
                kNumSingleTensors)) {
          return InvokeDirect<RetT>(args...);
        }
      }
    }

    // Stage-A layout & safety guard: validates uniform dtype/device and
    // writable-argument contracts BEFORE the contiguous fast path, materializes
    // non-contiguous tensors, and scatters back writable destinations only.
    const std::string *kname = key_ ? &key_->second : nullptr;
    kernel_guard::Scope layout_guard(kname, dev_type, std::is_void_v<RetT>,
                                     guard_profile_);
    [[maybe_unused]] int arg_index = 0;
    (layout_guard.Prepare(arg_index++, args), ...);
    layout_guard.FinalizeBeforeCall();
#ifdef PROFILE_MODE
    if (layout_guard.materialized()) {
      SetProfileContext(saved_ctx.name, saved_ctx.device);
    }
    const auto &ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    void *arg_ptrs[sizeof...(ArgsT) > 0 ? sizeof...(ArgsT) : 1] = {
        static_cast<void *>(&args)...};

    if constexpr (std::is_void_v<RetT>) {
      invoker_(func_ptr_, nullptr, arg_ptrs);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      layout_guard.Finish();
      return;
    } else {
      std::optional<RetT> ret;
      invoker_(func_ptr_, &ret, arg_ptrs);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      layout_guard.Finish();
      return std::move(*ret);
    }
  }

  // Registered kernel name (nullptr for kernels constructed outside the
  // Dispatcher). Used by the layout guard for diagnostics.
  const std::string *name() const;

 private:
  friend class Dispatcher;

  template <typename RetT, class... ArgsT>
  RetT InvokeDirect(ArgsT &...args) const {
#ifdef PROFILE_MODE
    const ProfileContext ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif
    void *arg_ptrs[sizeof...(ArgsT) > 0 ? sizeof...(ArgsT) : 1] = {
        static_cast<void *>(&args)...};
    if constexpr (std::is_void_v<RetT>) {
      invoker_(func_ptr_, nullptr, arg_ptrs);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return;
    } else {
      std::optional<RetT> ret;
      invoker_(func_ptr_, &ret, arg_ptrs);
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return std::move(*ret);
    }
  }

  template <typename RetT, class... ArgsT>
  void CheckSignature() const {
    if (sig_tag_ == detail::SignatureTag<RetT, std::decay_t<ArgsT>...>()) {
      return;
    }
    const char *kname = key_ ? key_->second.c_str() : "<unnamed>";
    CHECK(ret_type_ == std::type_index(typeid(RetT)))
        << "KernelFunction return type mismatch for " << kname << ": expected "
        << ret_type_.name() << ", got " << typeid(RetT).name();
    CHECK(arg_types_size_ == sizeof...(ArgsT))
        << "KernelFunction arity mismatch for " << kname << ": expected "
        << arg_types_size_ << ", got " << sizeof...(ArgsT);
    if constexpr (sizeof...(ArgsT) > 0) {
      CHECK(arg_types_data_ != nullptr);
      const std::type_index actual[sizeof...(ArgsT)] = {
          std::type_index(typeid(std::decay_t<ArgsT>))...};
      for (size_t i = 0; i < sizeof...(ArgsT); ++i) {
        CHECK(arg_types_data_[i] == actual[i])
            << "KernelFunction arg " << i << " type mismatch for " << kname
            << ": expected " << arg_types_data_[i].name() << ", got "
            << actual[i].name();
      }
    }
  }

  void *func_ptr_ = nullptr;
  InvokerT invoker_ = nullptr;
  const void *sig_tag_ = nullptr;
  std::type_index ret_type_{typeid(void)};
  const std::type_index *arg_types_data_ = nullptr;
  size_t arg_types_size_ = 0;
  const std::pair<Device::DeviceType, std::string> *key_ = nullptr;
  kernel_guard::KernelProfile guard_profile_{};
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  struct KeyView {
    Device::DeviceType first;
    std::string_view second;

    constexpr KeyView(Device::DeviceType device,
                      std::string_view kernel_name) noexcept
        : first(device), second(kernel_name) {}
    KeyView(const KeyT &key) noexcept : first(key.first), second(key.second) {}
  };

  static Dispatcher &Instance();

  bool HasKernel(KeyView key) const;

  const KernelFunction &GetKernel(KeyView key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    auto it = key_to_kernel_map_
                  .emplace(key, KernelFunction(std::forward<FuncT>(kernel)))
                  .first;
    // std::map nodes are stable, so &it->first outlives every copy of the
    // KernelFunction handed out by GetKernel().
    it->second.key_ = &it->first;
    it->second.guard_profile_ =
        kernel_guard::BuildKernelProfile(key.second, key.first);
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyView key, ArgsT &&...args) const {
    const auto &kernel = this->GetKernel(key);
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  struct KeyLess {
    using is_transparent = void;

    bool operator()(const KeyT &lhs, const KeyT &rhs) const noexcept {
      return lhs.first != rhs.first ? lhs.first < rhs.first
                                    : lhs.second < rhs.second;
    }
    bool operator()(const KeyT &lhs, KeyView rhs) const noexcept {
      return lhs.first != rhs.first ? lhs.first < rhs.first
                                    : std::string_view(lhs.second) < rhs.second;
    }
    bool operator()(KeyView lhs, const KeyT &rhs) const noexcept {
      return lhs.first != rhs.first ? lhs.first < rhs.first
                                    : lhs.second < std::string_view(rhs.second);
    }
  };

  std::map<KeyT, KernelFunction, KeyLess> key_to_kernel_map_;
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
