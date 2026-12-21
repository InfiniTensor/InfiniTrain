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

#include "infini_train/src/layout_internal.h"
#include "infini_train/src/stride_feedback_internal.h"

namespace infini_train {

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
  if (it == key_to_kernel_map_.end()) {
    return false;
  }
  const auto &caps = it->second.Capabilities();
  return caps.SupportsDtype(dtype) && caps.SupportsStridedArgument(0) &&
         caps.SupportsStridedArgument(1);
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
  if (it == key_to_kernel_map_.end()) {
    return false;
  }
  const auto &caps = it->second.Capabilities();
  return caps.SupportsDtype(dtype) && caps.SupportsStridedArgument(0);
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
  if (capabilities.is_materialization_kernel ||
      !Dispatcher::Instance().HasKernel({device, "StridedCopy"})) {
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
