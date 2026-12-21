#pragma once

// IWYU pragma: no_include <iterator>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>  // IWYU pragma: keep
#include <typeindex>
#include <typeinfo>  // IWYU pragma: keep
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class Tensor;

template <DataType... Dtypes>
consteval uint32_t AllowedDtypes() {
  static_assert(((static_cast<unsigned>(Dtypes) < 32) && ...));
  return (uint32_t{0} | ... | (uint32_t{1} << static_cast<unsigned>(Dtypes)));
}

enum class ArgMutability : uint8_t {
  kUnknown = 0,
  kReadOnly = 1,
  kWritable = 2
};

// Registered beside each implementation; unadapted kernels use defaults.
struct KernelCapabilities {
  bool strided_inputs = false;
  bool float32_only = false;
  // Bit i uses the full zero-based parameter list, including scalars.
  // AccumulateGrad(gradient, rate, target) declares MutatedArgs<2>().
  uint64_t mutated_arg_mask = 0;
  // Exceptions to strided_inputs, using the same parameter numbering.
  uint64_t contiguous_arg_mask = 0;
  bool mutability_declared = false;
  // A zero mask adds no restriction to the legacy float32_only flag.
  uint32_t allowed_dtypes_mask = 0;
  bool allow_cross_device = false;
  bool is_materialization_kernel = false;

  constexpr KernelCapabilities() = default;
  constexpr KernelCapabilities(bool strided, bool f32_only,
                               uint64_t mutated_mask = 0,
                               uint64_t contiguous_mask = 0)
      : strided_inputs(strided),
        float32_only(f32_only),
        mutated_arg_mask(mutated_mask),
        contiguous_arg_mask(contiguous_mask),
        mutability_declared(true) {}

  constexpr bool SupportsDtype(DataType dtype) const {
    if (float32_only && dtype != DataType::kFLOAT32) {
      return false;
    }
    const auto bit = static_cast<unsigned>(dtype);
    return !allowed_dtypes_mask ||
           (bit < 32 && (allowed_dtypes_mask & (uint32_t{1} << bit)));
  }

  constexpr ArgMutability ArgumentMutability(unsigned index) const {
    if (!mutability_declared || index >= 64) return ArgMutability::kUnknown;
    return ((mutated_arg_mask >> index) & 1ULL) ? ArgMutability::kWritable
                                                : ArgMutability::kReadOnly;
  }

  constexpr bool MutatesArgument(unsigned index) const {
    return ArgumentMutability(index) == ArgMutability::kWritable;
  }

  constexpr bool RequiresContiguousArgument(unsigned index) const {
    return index < 64 && ((contiguous_arg_mask >> index) & 1ULL);
  }

  constexpr bool SupportsStridedArgument(unsigned index) const {
    return strided_inputs && !RequiresContiguousArgument(index);
  }
};

template <uint64_t Mask>
struct MutatedArgMask {
  static constexpr uint64_t kMask = Mask;
  constexpr operator uint64_t() const noexcept { return Mask; }
};

template <uint64_t Mask>
struct ContiguousArgMask {
  static constexpr uint64_t kMask = Mask;
  constexpr operator uint64_t() const noexcept { return Mask; }
};

template <unsigned... Indices>
consteval auto MutatedArgs() {
  static_assert(((Indices < 64) && ...));
  return MutatedArgMask<(uint64_t{0} | ... | (uint64_t{1} << Indices))>{};
}

template <unsigned... Indices>
consteval auto ContiguousArgs() {
  static_assert(((Indices < 64) && ...));
  return ContiguousArgMask<(uint64_t{0} | ... | (uint64_t{1} << Indices))>{};
}

// Keep masks in the type until registration can check the kernel signature.
template <uint64_t MutatedMask = 0, uint64_t ContiguousMask = 0>
struct StaticKernelCapabilities {
  bool strided_inputs = false;
  bool float32_only = false;
  uint32_t allowed_dtypes_mask = 0;
  bool allow_cross_device = false;
  bool is_materialization_kernel = false;

  constexpr operator KernelCapabilities() const noexcept {
    KernelCapabilities caps(strided_inputs, float32_only, MutatedMask,
                            ContiguousMask);
    caps.allowed_dtypes_mask = allowed_dtypes_mask;
    caps.allow_cross_device = allow_cross_device;
    caps.is_materialization_kernel = is_materialization_kernel;
    return caps;
  }
};

constexpr KernelCapabilities MakeKernelCapabilities() { return {}; }

constexpr auto MakeKernelCapabilities(bool strided, bool f32_only) {
  return StaticKernelCapabilities<>{strided, f32_only};
}

template <uint64_t M>
constexpr auto MakeKernelCapabilities(bool strided, bool f32_only,
                                      MutatedArgMask<M>) {
  return StaticKernelCapabilities<M>{strided, f32_only};
}

template <uint64_t M, uint64_t C>
constexpr auto MakeKernelCapabilities(bool strided, bool f32_only,
                                      MutatedArgMask<M>, ContiguousArgMask<C>) {
  return StaticKernelCapabilities<M, C>{strided, f32_only};
}

template <uint64_t C>
constexpr auto MakeKernelCapabilities(bool strided, bool f32_only,
                                      ContiguousArgMask<C>) {
  return StaticKernelCapabilities<0, C>{strided, f32_only};
}

template <uint64_t M, uint64_t C>
constexpr auto MakeKernelCapabilities(StaticKernelCapabilities<M, C> caps) {
  return caps;
}

constexpr KernelCapabilities MakeKernelCapabilities(
    const KernelCapabilities &caps) {
  return caps;
}

constexpr auto DtypeCapabilities(bool strided, uint32_t mask) {
  auto caps = MakeKernelCapabilities(strided, false);
  caps.allowed_dtypes_mask = mask;
  return caps;
}

template <uint64_t M>
constexpr auto DtypeCapabilities(bool strided, uint32_t mask,
                                 MutatedArgMask<M> mutated) {
  auto caps = MakeKernelCapabilities(strided, false, mutated);
  caps.allowed_dtypes_mask = mask;
  return caps;
}

template <uint64_t M, uint64_t C>
constexpr auto DtypeCapabilities(bool strided, uint32_t mask,
                                 MutatedArgMask<M> mutated,
                                 ContiguousArgMask<C> contiguous) {
  auto caps = MakeKernelCapabilities(strided, false, mutated, contiguous);
  caps.allowed_dtypes_mask = mask;
  return caps;
}

constexpr auto CrossDeviceCapabilities() {
  auto caps = MakeKernelCapabilities(false, false);
  caps.allow_cross_device = true;
  return caps;
}

constexpr auto MaterializationCapabilities() {
  auto caps = MakeKernelCapabilities(true, false, MutatedArgs<0>());
  caps.is_materialization_kernel = true;
  return caps;
}

namespace detail {

template <typename T>
struct ContainsTensorImpl : std::is_same<T, Tensor> {};

template <typename T>
struct ContainsTensorType
    : ContainsTensorImpl<std::remove_all_extents_t<std::remove_cvref_t<T>>> {};

template <typename T>
struct ContainsTensorImpl<T *> : ContainsTensorType<T> {};

template <template <typename...> class Wrap, typename... Ts>
struct ContainsTensorImpl<Wrap<Ts...>>
    : std::disjunction<ContainsTensorType<Ts>...> {};

// Containers such as array and span also have a non-type extent parameter.
template <template <typename, auto> class Wrap, typename T, auto N>
struct ContainsTensorImpl<Wrap<T, N>> : ContainsTensorType<T> {};

template <typename T>
inline constexpr bool kIsTensorArg =
    std::is_same_v<T, std::shared_ptr<Tensor>> ||
    std::is_same_v<T, std::vector<std::shared_ptr<Tensor>>> ||
    std::is_same_v<T, std::vector<std::vector<std::shared_ptr<Tensor>>>>;

template <typename... ParamsT, size_t... I>
consteval uint64_t TensorArgMask(std::index_sequence<I...>) {
  static_assert(sizeof...(ParamsT) <= 64);
  return (uint64_t{0} | ... |
          (uint64_t{kIsTensorArg<std::decay_t<ParamsT>>} << I));
}

// Only a top-level argument may preserve the caller's list address for identity
// checks.
template <typename T>
inline constexpr bool kIsIdentityTensorListPtr =
    std::is_same_v<std::decay_t<T>,
                   const std::vector<std::shared_ptr<Tensor>> *>;

bool FeedbackEnabledFast() noexcept;
void RecordKernelCall();

bool FastCheckSingleTensor(const Tensor *tensor, Device::DeviceType backend,
                           const KernelCapabilities &caps, unsigned arg_index,
                           Device &first_device, int &forced_cache);

inline bool FastCheckStrideTensor(const std::shared_ptr<Tensor> &tensor,
                                  Device::DeviceType backend,
                                  const KernelCapabilities &caps,
                                  unsigned arg_index, Device &first_device,
                                  int &forced_cache) {
  if (!tensor) return true;
  return FastCheckSingleTensor(tensor.get(), backend, caps, arg_index,
                               first_device, forced_cache);
}

template <typename TensorT>
  requires std::is_same_v<TensorT, Tensor>
inline bool FastCheckStrideTensor(
    const std::vector<std::shared_ptr<TensorT>> &tensors,
    Device::DeviceType backend, const KernelCapabilities &caps,
    unsigned arg_index, Device &first_device, int &forced_cache) {
  for (const auto &tensor : tensors) {
    if (!FastCheckStrideTensor(tensor, backend, caps, arg_index, first_device,
                               forced_cache))
      return false;
  }
  return true;
}

template <typename TensorT>
  requires std::is_same_v<TensorT, Tensor>
inline bool FastCheckStrideTensor(
    const std::vector<std::vector<std::shared_ptr<TensorT>>> &tensor_lists,
    Device::DeviceType backend, const KernelCapabilities &caps,
    unsigned arg_index, Device &first_device, int &forced_cache) {
  for (const auto &tensors : tensor_lists) {
    if (!FastCheckStrideTensor(tensors, backend, caps, arg_index, first_device,
                               forced_cache))
      return false;
  }
  return true;
}

template <typename T>
inline bool FastCheckStrideTensor(const T &, Device::DeviceType,
                                  const KernelCapabilities &, unsigned,
                                  Device &, int &) {
  return true;
}

template <typename... ArgsT>
inline bool FastCheckKernelArgs(Device::DeviceType backend,
                                const KernelCapabilities &caps,
                                const ArgsT &...args) {
  if constexpr (!(kIsTensorArg<ArgsT> || ...)) {
    return true;
  } else {
    Device first_device(Device::DeviceType::kInvalid, -1);
    int forced_cache = -1;
    unsigned arg_index = 0;
    return (FastCheckStrideTensor(args, backend, caps, arg_index++,
                                  first_device, forced_cache) &&
            ...);
  }
}

std::shared_ptr<Tensor> PrepareStrideTensor(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::shared_ptr<Tensor> &tensor, unsigned arg_index,
    Device *expected_device = nullptr);

void PrepareStrideTensorList(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::vector<std::shared_ptr<Tensor>> &tensors,
    std::vector<std::shared_ptr<Tensor>> &replacement, unsigned arg_index,
    Device *expected_device = nullptr);

void PrepareStrideNestedTensorList(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &tensor_lists,
    std::vector<std::vector<std::shared_ptr<Tensor>>> &replacement,
    unsigned arg_index, Device *expected_device = nullptr);

template <typename T>
struct PreparedStrideArg {
  static_assert(!ContainsTensorType<T>::value, "Unsupported Tensor argument");

  void Prepare(const T &arg, const std::string &, Device::DeviceType,
               const KernelCapabilities &, ArgMutability, unsigned, Device *) {
    value = std::addressof(arg);
  }

  const T &Get() const { return *value; }

  const T *value = nullptr;
};

// Array and function arguments decay to temporary pointer values.
template <typename T>
struct PreparedStrideArg<T *> {
  static_assert(!ContainsTensorType<T *>::value, "Unsupported Tensor pointer");

  void Prepare(T *arg, const std::string &, Device::DeviceType,
               const KernelCapabilities &, ArgMutability, unsigned, Device *) {
    value = arg;
  }

  T *const &Get() const { return value; }

  T *value = nullptr;
};

template <>
struct PreparedStrideArg<const std::vector<std::shared_ptr<Tensor>> *> {
  constexpr void Prepare(const std::vector<std::shared_ptr<Tensor>> *arg,
                         const std::string &, Device::DeviceType,
                         const KernelCapabilities &, ArgMutability, unsigned,
                         Device *) {
    value = arg;
  }

  constexpr const std::vector<std::shared_ptr<Tensor>> *const &Get() const {
    return value;
  }

  const std::vector<std::shared_ptr<Tensor>> *value = nullptr;
};

template <typename T>
  requires kIsTensorArg<T>
struct PreparedStrideArg<T> {
  void Prepare(const T &arg, const std::string &name, Device::DeviceType device,
               const KernelCapabilities &capabilities, ArgMutability mutability,
               unsigned arg_index, Device *expected_device) {
    if constexpr (std::is_same_v<T, std::shared_ptr<Tensor>>) {
      replacement = PrepareStrideTensor(name, device, capabilities, mutability,
                                        arg, arg_index, expected_device);
      value = replacement ? &replacement : &arg;
    } else if constexpr (std::is_same_v<T, std::vector<std::vector<
                                               std::shared_ptr<Tensor>>>>) {
      PrepareStrideNestedTensorList(name, device, capabilities, mutability, arg,
                                    replacement, arg_index, expected_device);
      value = replacement.empty() ? &arg : &replacement;
    } else {
      PrepareStrideTensorList(name, device, capabilities, mutability, arg,
                              replacement, arg_index, expected_device);
      value = replacement.empty() ? &arg : &replacement;
    }
  }

  const T &Get() const { return *value; }

  const T *value = nullptr;
  T replacement;
};

}  // namespace detail

class KernelFunction {
 public:
  template <typename RetT, typename... ParamsT>
  explicit KernelFunction(RetT (*func)(ParamsT...), std::string name = {},
                          Device::DeviceType device = Device::DeviceType::kCPU,
                          KernelCapabilities capabilities = {})
      : signature_(typeid(RetT(std::decay_t<ParamsT>...))),
        function_(reinterpret_cast<ErasedFunc>(func)),
        thunk_(reinterpret_cast<ErasedFunc>(&Invoke<RetT, ParamsT...>)),
        name_(std::move(name)),
        device_(device),
        capabilities_(capabilities) {}

  template <typename RetT, typename... ParamsT, uint64_t MutatedMask,
            uint64_t ContiguousMask>
  explicit KernelFunction(
      RetT (*func)(ParamsT...), std::string name, Device::DeviceType device,
      StaticKernelCapabilities<MutatedMask, ContiguousMask> capabilities)
      : KernelFunction(func, std::move(name), device,
                       static_cast<KernelCapabilities>(capabilities)) {
    constexpr auto tensor_mask = detail::TensorArgMask<ParamsT...>(
        std::index_sequence_for<ParamsT...>{});
    static_assert((MutatedMask & ~tensor_mask) == 0,
                  "MutatedArgs must refer to existing tensor parameters");
    static_assert((ContiguousMask & ~tensor_mask) == 0,
                  "ContiguousArgs must refer to existing tensor parameters");
  }

  const std::string &Name() const;
  const KernelCapabilities &Capabilities() const;

  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT &&...args) const {
    static_assert(sizeof...(ArgsT) <= 64);
    static_assert(((detail::kIsTensorArg<std::decay_t<ArgsT>> ||
                    detail::kIsIdentityTensorListPtr<ArgsT> ||
                    !detail::ContainsTensorType<ArgsT>::value) &&
                   ...),
                  "Unsupported Tensor argument: expected a shared tensor, "
                  "tensor list, nested tensor list or identity list pointer");
    if (signature_ != std::type_index(typeid(RetT(std::decay_t<ArgsT>...))))
      throw std::invalid_argument(name_ + ": kernel signature mismatch");
#ifdef PROFILE_MODE
    // A caller can cache kernels and invoke them in any lookup order.
    SetProfileContext(name_, device_);
    const ProfileRecordGuard profile_record(GetProfileContext());
#endif
    if (!detail::FeedbackEnabledFast() &&
        detail::FastCheckKernelArgs(device_, capabilities_, args...)) {
      using Thunk = RetT (*)(ErasedFunc, const std::decay_t<ArgsT> &...);
      return reinterpret_cast<Thunk>(thunk_)(function_, args...);
    }
    return CallPrepared<RetT>(std::index_sequence_for<ArgsT...>{}, args...);
  }

 private:
  using ErasedFunc = void (*)();

  // Only invoke erased pointers after restoring their original function types.
  template <typename RetT, typename... ParamsT>
  static RetT Invoke(ErasedFunc func, const std::decay_t<ParamsT> &...args) {
    return reinterpret_cast<RetT (*)(ParamsT...)>(func)(args...);
  }

  template <typename RetT, size_t... I, typename... ArgsT>
  RetT CallPrepared(std::index_sequence<I...>, ArgsT &...args) const {
    Device expected_device(Device::DeviceType::kInvalid, -1);
    std::tuple<detail::PreparedStrideArg<std::decay_t<ArgsT>>...> prepared;
    (std::get<I>(prepared).Prepare(
         args, name_, device_, capabilities_,
         capabilities_.ArgumentMutability(static_cast<unsigned>(I)),
         static_cast<unsigned>(I), &expected_device),
     ...);
    detail::RecordKernelCall();

    using Thunk = RetT (*)(ErasedFunc, const std::decay_t<ArgsT> &...);
    return reinterpret_cast<Thunk>(thunk_)(function_,
                                           std::get<I>(prepared).Get()...);
  }

  std::type_index signature_;
  ErasedFunc function_;
  ErasedFunc thunk_;
  std::string name_;
  Device::DeviceType device_;
  KernelCapabilities capabilities_;
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  struct LookupKey {
    constexpr LookupKey(Device::DeviceType device, const char *name)
        : first(device), second(name) {}
    constexpr LookupKey(Device::DeviceType device, std::string_view name)
        : first(device), second(name) {}
    constexpr LookupKey(Device::DeviceType device, const std::string &name)
        : first(device), second(name) {}
    constexpr LookupKey(const KeyT &key)
        : first(key.first), second(key.second) {}

    template <
        typename NameT,
        std::enable_if_t<std::is_convertible_v<const NameT &, std::string_view>,
                         int> = 0>
    constexpr LookupKey(const std::pair<Device::DeviceType, NameT> &key)
        : first(key.first), second(key.second) {}

    Device::DeviceType first;
    std::string_view second;
  };

  static Dispatcher &Instance();

  bool SupportsForwardLayoutViews(Device::DeviceType device,
                                  DataType dtype) const;
  bool SupportsLayoutViews(Device::DeviceType device) const;
  bool SupportsLayoutViews(Device::DeviceType device, DataType dtype) const;
  bool HasKernel(LookupKey key) const;

  const KernelFunction &GetKernel(LookupKey key) const;

  template <typename FuncT, typename CapabilitiesT = KernelCapabilities>
  void Register(const KeyT &key, FuncT &&kernel,
                CapabilitiesT capabilities = {}) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    key_to_kernel_map_.emplace(
        key, KernelFunction(kernel, key.second, key.first, capabilities));
  }

  template <typename RetT, class... ArgsT>
  RetT Call(LookupKey key, ArgsT &&...args) const {
    const auto &kernel = GetKernel(key);
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  struct KeyHash {
    using is_transparent = void;
    size_t operator()(LookupKey key) const noexcept;
  };

  struct KeyEqual {
    using is_transparent = void;
    constexpr bool operator()(LookupKey lhs, LookupKey rhs) const noexcept {
      return lhs.first == rhs.first && lhs.second == rhs.second;
    }
  };

  std::unordered_map<KeyT, KernelFunction, KeyHash, KeyEqual>
      key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL_WITH_CAPABILITIES(device, kernel_name, kernel_func, \
                                          ...)                              \
  [[maybe_unused]] static const bool CAT(                                   \
      infini_train_kernel_,                                                 \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {            \
    infini_train::Dispatcher::Instance().Register(                          \
        {device, #kernel_name}, kernel_func,                                \
        infini_train::MakeKernelCapabilities(__VA_ARGS__));                 \
    return true;                                                            \
  }();

#define REGISTER_KERNEL(device, kernel_name, kernel_func)                 \
  [[maybe_unused]] static const bool CAT(                                 \
      infini_train_kernel_,                                               \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {          \
    infini_train::Dispatcher::Instance().Register({device, #kernel_name}, \
                                                  kernel_func);           \
    return true;                                                          \
  }();
