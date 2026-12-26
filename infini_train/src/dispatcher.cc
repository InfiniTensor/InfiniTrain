#include "infini_train/include/dispatcher.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/composite_copy_internal.h"
#include "infini_train/src/layout_internal.h"
#include "infini_train/src/stride_feedback_internal.h"

namespace infini_train {
#ifndef USE_CUDA
namespace {

thread_local int tls_composite_copy_depth = 0;

bool HasSupportingKernel(const Dispatcher &dispatcher,
                         Device::DeviceType device, std::string_view name,
                         DataType dtype, bool check_dtype = true) {
  const Dispatcher::LookupKey key{device, name};
  if (!dispatcher.HasKernel(key)) return false;
  if (!check_dtype) return true;
  return dispatcher.GetKernel(key).Capabilities().SupportsDtype(dtype);
}

bool HasPrivateUse1CompositeCopy(const Dispatcher &dispatcher,
                                 Device::DeviceType device, DataType dtype) {
  if (device != Device::DeviceType::kPrivateUse1) return false;
  const bool check_numeric = (dtype != DataType::kBOOL);
  return HasSupportingKernel(dispatcher, device, "SliceForward", dtype,
                             check_numeric) &&
         HasSupportingKernel(dispatcher, device, "TransposeForward", dtype,
                             check_numeric) &&
         HasSupportingKernel(dispatcher, device, "SliceBackward", dtype,
                             check_numeric) &&
         HasSupportingKernel(dispatcher, device, "ConcatForward", dtype,
                             check_numeric);
}

ArgMutability LookupKnownFrameworkKernelMutability(std::string_view name,
                                                   unsigned arg_index) {
  if (arg_index >= 64) return ArgMutability::kUnknown;
  if (name == "Fill" || name == "LinearForwardOut" ||
      name == "LinearBackwardInputOut" || name == "MatmulBackwardInputOut" ||
      name == "MatmulBackwardOtherOut" || name == "SwiGLUBackwardInPlace") {
    return arg_index == 0 ? ArgMutability::kWritable : ArgMutability::kReadOnly;
  }
  if (name == "StridedCopy") {
    return arg_index == 0 ? ArgMutability::kWritable : ArgMutability::kReadOnly;
  }
  if (name == "AccumulateGrad" || name == "EmbeddingBackwardAccumulate") {
    return arg_index == 2 ? ArgMutability::kWritable : ArgMutability::kReadOnly;
  }
  if (name == "AdamAccumulateGrad") {
    return (arg_index >= 1 && arg_index <= 3) ? ArgMutability::kWritable
                                              : ArgMutability::kReadOnly;
  }

  static constexpr std::string_view kKnownReadOnlyKernels[] = {
      "Cast",
      "SliceForward",
      "SliceBackward",
      "TransposeForward",
      "TransposeBackward",
      "ConcatForward",
      "ConcatBackward",
      "SplitForward",
      "SplitBackward",
      "StackForward",
      "StackBackward",
      "RepeatInterleaveForward",
      "RepeatInterleaveBackward",
      "AddForward",
      "AddBackward",
      "SubForward",
      "SubBackward",
      "MulForward",
      "MulBackward",
      "DivForward",
      "DivBackward",
      "AddScalarForward",
      "AddScalarBackward",
      "MulScalarForward",
      "MulScalarBackward",
      "PowForward",
      "PowBackward",
      "NegForward",
      "NegBackward",
      "ReciprocalForward",
      "ReciprocalBackward",
      "SinForward",
      "SinBackward",
      "CosForward",
      "CosBackward",
      "TanhForward",
      "TanhBackward",
      "SigmoidForward",
      "SigmoidBackward",
      "ExpForward",
      "ExpBackward",
      "LogForward",
      "LogBackward",
      "RsqrtForward",
      "RsqrtBackward",
      "EqualsForward",
      "EqualsScalarForward",
      "LtForward",
      "LtScalarForward",
      "LeForward",
      "LeScalarForward",
      "GtForward",
      "GtScalarForward",
      "GeForward",
      "GeScalarForward",
      "AndForward",
      "OrForward",
      "SumForward",
      "SumBackward",
      "MeanForward",
      "MeanBackward",
      "MaxForward",
      "MaxBackward",
      "MinForward",
      "MinBackward",
      "LayerNormForward",
      "LayerNormBackward",
      "RMSNormForward",
      "RMSNormBackward",
      "SoftmaxForward",
      "SoftmaxBackward",
      "CrossEntropyForward",
      "CrossEntropyBackward",
      "LinearForward",
      "LinearBackwardInput",
      "LinearBackwardWeight",
      "LinearBackwardBias",
      "MatmulForward",
      "MatmulBackwardInput",
      "MatmulBackwardOther",
      "EmbeddingForward",
      "EmbeddingBackward",
      "GatherForward",
      "GatherBackward",
      "ScatterForward",
      "ScatterBackward",
      "MaskForward",
      "MaskBackward",
      "TrilForward",
      "TrilBackward",
      "TriuForward",
      "TriuBackward",
      "SwiGLUForward",
      "SwiGLUBackward",
      "TopKForward",
      "TopKBackward",
      "OuterForward",
      "OuterBackward",
      "VocabParallelCrossEntropyBackward",
      "NoOpForward",
      "NoOpBackward",
  };
  for (const auto known : kKnownReadOnlyKernels) {
    if (name == known) return ArgMutability::kReadOnly;
  }
  return ArgMutability::kUnknown;
}

}  // namespace

namespace detail {

bool InCompositeCopy() noexcept { return tls_composite_copy_depth > 0; }

ScopedCompositeCopyGuard::ScopedCompositeCopyGuard() noexcept {
  ++tls_composite_copy_depth;
}

ScopedCompositeCopyGuard::~ScopedCompositeCopyGuard() noexcept {
  --tls_composite_copy_depth;
}

}  // namespace detail
#endif

const std::string &KernelFunction::Name() const { return name_; }

const KernelCapabilities &KernelFunction::Capabilities() const {
  return capabilities_;
}

size_t Dispatcher::KeyHash::operator()(LookupKey key) const noexcept {
  const auto device = static_cast<size_t>(static_cast<uint8_t>(key.first));
  return std::hash<std::string_view>{}(key.second) ^
         (device * 0x9e3779b97f4a7c15ULL);
}

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::SupportsForwardLayoutViews(Device::DeviceType device,
                                            DataType dtype) const {
  const auto it = key_to_kernel_map_.find(LookupKey{device, "StridedCopy"});
  if (it != key_to_kernel_map_.end()) {
    const auto &caps = it->second.Capabilities();
    return caps.SupportsDtype(dtype) && caps.SupportsStridedArgument(0) &&
           caps.SupportsStridedArgument(1);
  }
#ifndef USE_CUDA
  return HasPrivateUse1CompositeCopy(*this, device, dtype);
#else
  return false;
#endif
}

bool Dispatcher::SupportsLayoutViews(Device::DeviceType device) const {
  return SupportsLayoutViews(device, DataType::kFLOAT32);
}

bool Dispatcher::SupportsLayoutViews(Device::DeviceType device,
                                     DataType dtype) const {
  if (!SupportsForwardLayoutViews(device, dtype)) {
    return false;
  }
  if (!IsFloatingPointDType(dtype)) {
    return true;
  }
  const auto it = key_to_kernel_map_.find(LookupKey{device, "ExpandBackward"});
  if (it != key_to_kernel_map_.end()) {
    const auto &caps = it->second.Capabilities();
    return caps.SupportsDtype(dtype) && caps.SupportsStridedArgument(0);
  }
#ifndef USE_CUDA
  if (!HasPrivateUse1CompositeCopy(*this, device, dtype)) {
    return false;
  }
  const DataType acc_dtype =
      (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16)
          ? DataType::kFLOAT32
          : dtype;
  return HasSupportingKernel(*this, device, "Fill", dtype) &&
         HasSupportingKernel(*this, device, "SumForward", acc_dtype) &&
         (acc_dtype == dtype ||
          (HasSupportingKernel(*this, device, "Cast", dtype) &&
           HasSupportingKernel(*this, device, "Cast", acc_dtype)));
#else
  return false;
#endif
}

bool Dispatcher::HasKernel(LookupKey key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(LookupKey key) const {
  const auto it = key_to_kernel_map_.find(key);
  CHECK(it != key_to_kernel_map_.end())
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
  return it->second;
}

namespace detail {

bool FeedbackEnabledFast() noexcept { return StrideFeedback::Enabled(); }

bool FastCheckSingleTensor(const Tensor *tensor, Device::DeviceType backend,
                           const KernelCapabilities &caps, unsigned arg_index,
                           Device &first_device, int &forced_cache) {
  const Device dev = tensor->GetDevice();
  if (dev.type() != backend) return false;
  if (first_device.type() == Device::DeviceType::kInvalid) {
    first_device = dev;
  } else if (dev != first_device && !caps.allow_cross_device) {
    return false;
  }
  if (!caps.SupportsDtype(tensor->Dtype())) {
    return false;
  }
  if (tensor->IsContiguous()) return true;
  if (!caps.SupportsStridedArgument(arg_index) || !caps.mutability_declared)
    return false;
  if (caps.is_materialization_kernel || caps.MutatesArgument(arg_index)) {
    return true;
  }
  if (forced_cache < 0) forced_cache = LayoutConfig::Forced() ? 1 : 0;
  return forced_cache == 0;
}

bool UseLayoutViews(const Tensor &tensor) {
  // Capability queries do not imply that an operation actually made a copy.
  return !LayoutConfig::LegacyViews() &&
         Dispatcher::Instance().SupportsLayoutViews(tensor.GetDevice().type(),
                                                    tensor.Dtype());
}

std::shared_ptr<Tensor> PrepareStrideTensor(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::shared_ptr<Tensor> &t, unsigned arg_index,
    Device *expected_device) {
  if (!t) return nullptr;
  const Device dev = t->GetDevice();
  if (dev.type() != device)
    throw std::invalid_argument(
        name + ": input backend does not match kernel backend");
  if (expected_device) {
    if (expected_device->type() == Device::DeviceType::kInvalid) {
      *expected_device = dev;
    } else if (dev != *expected_device && !capabilities.allow_cross_device) {
      throw std::invalid_argument(name + ": expected tensors on " +
                                  expected_device->ToString() + ", got " +
                                  dev.ToString());
    }
  }
  if (!capabilities.SupportsDtype(t->Dtype())) {
    throw std::invalid_argument(name + ": unsupported dtype " +
                                kDataTypeToDesc.at(t->Dtype()) + " on " +
                                dev.ToString());
  }
  const bool contiguous = t->IsContiguous();
#ifndef USE_CUDA
  if (!contiguous && mutability == ArgMutability::kUnknown &&
      !capabilities.mutability_declared &&
      device == Device::DeviceType::kPrivateUse1) {
    // A same-named CPU extension need not share the vendor mutation contract.
    mutability = LookupKnownFrameworkKernelMutability(name, arg_index);
  }
#endif
  if (!contiguous && mutability == ArgMutability::kUnknown)
    throw std::runtime_error(name +
                             ": unknown argument mutability for strided input");
  const bool writable = mutability == ArgMutability::kWritable;
  const bool force_contiguous = !contiguous && !writable &&
                                !capabilities.is_materialization_kernel &&
                                LayoutConfig::Forced();
  if (contiguous ||
      (capabilities.SupportsStridedArgument(arg_index) && !force_contiguous)) {
    if (StrideFeedback::Enabled()) [[unlikely]]
      RecordStrideEvent(name, *t, StrideFallbackReason::kDirect, 0, arg_index,
                        capabilities.is_materialization_kernel);
    return nullptr;
  }
  if (writable) {
    if (capabilities.strided_inputs &&
        capabilities.RequiresContiguousArgument(arg_index))
      throw std::invalid_argument(
          name + ": writable argument requires contiguous storage");
    throw std::runtime_error(name + ": unadapted strided mutation");
  }
  const bool can_materialize =
      Dispatcher::Instance().HasKernel({device, "StridedCopy"})
#ifndef USE_CUDA
      || (device == Device::DeviceType::kPrivateUse1 && !InCompositeCopy() &&
          Dispatcher::Instance().SupportsForwardLayoutViews(device, t->Dtype()))
#endif
      ;
  if (capabilities.is_materialization_kernel || !can_materialize) {
    throw std::runtime_error(
        name + ": backend does not support strided materialization");
  }
  auto out = std::make_shared<Tensor>(t->Dims(), t->Dtype(), dev);
  if (StrideFeedback::Enabled()) [[unlikely]] {
    const auto reason = force_contiguous
                            ? StrideFallbackReason::kForcedContiguous
                            : StrideFallbackReason::kKernelRequiresContiguous;
    RecordStrideEvent(name, *t, reason, t->SizeInBytes(), arg_index);
  }
  out->CopyFrom(*t);
  return out;
}

void PrepareStrideTensorList(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::vector<std::shared_ptr<Tensor>> &tensors,
    std::vector<std::shared_ptr<Tensor>> &replacement, unsigned arg_index,
    Device *expected_device) {
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    auto packed = PrepareStrideTensor(name, device, capabilities, mutability,
                                      *it, arg_index, expected_device);
    if (packed) {
      if (replacement.empty()) {
        replacement.reserve(tensors.size());
        replacement.insert(replacement.end(), tensors.begin(), it);
      }
      replacement.push_back(std::move(packed));
    } else if (!replacement.empty()) {
      replacement.push_back(*it);
    }
  }
}

void PrepareStrideNestedTensorList(
    const std::string &name, Device::DeviceType device,
    const KernelCapabilities &capabilities, ArgMutability mutability,
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &tensor_lists,
    std::vector<std::vector<std::shared_ptr<Tensor>>> &replacement,
    unsigned arg_index, Device *expected_device) {
  for (auto it = tensor_lists.begin(); it != tensor_lists.end(); ++it) {
    std::vector<std::shared_ptr<Tensor>> packed;
    PrepareStrideTensorList(name, device, capabilities, mutability, *it, packed,
                            arg_index, expected_device);
    if (!packed.empty()) {
      if (replacement.empty()) {
        replacement.reserve(tensor_lists.size());
        replacement.insert(replacement.end(), tensor_lists.begin(), it);
      }
      replacement.push_back(std::move(packed));
    } else if (!replacement.empty()) {
      replacement.push_back(*it);
    }
  }
}

}  // namespace detail
}  // namespace infini_train
