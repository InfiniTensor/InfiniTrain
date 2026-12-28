#include "infini_train/include/kernel_layout_guard.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

namespace infini_train::kernel_guard {
namespace {

// These kernels address each input, saved tensor and upstream gradient
// independently. Scalar operands use the same unary CUDA layout descriptors.
bool SupportsCudaStridedRead(std::string_view kernel) {
  if (kernel == "Cast" || kernel == "SliceBackward" ||
      kernel == "StackBackward" || kernel == "RepeatInterleaveForward" ||
      kernel == "RepeatInterleaveBackward" || kernel == "EqualsScalarForward" ||
      kernel == "LtScalarForward" || kernel == "LeScalarForward" ||
      kernel == "GtScalarForward" || kernel == "GeScalarForward") {
    return true;
  }
  if (kernel.ends_with("Forward")) {
    kernel.remove_suffix(7);
  } else if (kernel.ends_with("Backward")) {
    kernel.remove_suffix(8);
  } else {
    return false;
  }
  return kernel == "Neg" || kernel == "Sin" || kernel == "Cos" ||
         kernel == "Tanh" || kernel == "Sigmoid" || kernel == "Exp" ||
         kernel == "Log" || kernel == "Pow" || kernel == "Rsqrt" ||
         kernel == "Reciprocal" || kernel == "Add" || kernel == "Sub" ||
         kernel == "Mul" || kernel == "Div" || kernel == "LayerNorm" ||
         kernel == "AddScalar" || kernel == "MulScalar" || kernel == "Mean" ||
         kernel == "Sum" || kernel == "Max" || kernel == "Min";
}

// Kernels whose unmodified backend implementations dispatch on a single input
// dtype and read/write all remaining tensor arguments with that element size.
// Mixed dtypes would cause out-of-bounds memory access even when contiguous.
bool RequiresUniformDtype(std::string_view kernel) {
  return kernel == "SplitForward" || kernel == "SplitBackward" ||
         kernel == "StackForward" || kernel == "ConcatForward" ||
         kernel == "MatmulForward" || kernel == "LinearForward" ||
         kernel == "LayerNormForward" || kernel == "AccumulateGrad" ||
         kernel == "AdamAccumulateGrad" || kernel == "MaxBackward" ||
         kernel == "MinBackward";
}

// CPU kernels whose upstream implementations cast DataPtr() directly to float*
// without dtype dispatch. Rejecting non-FP32 before dispatch prevents
// 4-byte accesses on 2-byte BF16/FP16 CPU buffers.
bool IsCpuFloat32OnlyKernel(std::string_view kernel) {
  return kernel == "SplitForward" || kernel == "SplitBackward" ||
         kernel == "StackForward" || kernel == "MatmulForward" ||
         kernel == "LinearForward" || kernel == "LayerNormForward" ||
         kernel == "MeanForward" || kernel == "MeanBackward" ||
         kernel == "SumForward" || kernel == "SumBackward" ||
         kernel == "MaxForward" || kernel == "MaxBackward" ||
         kernel == "MinForward" || kernel == "MinBackward" ||
         kernel == "MaskForward" || kernel == "MaskBackward" ||
         kernel == "TrilForward" || kernel == "TrilBackward" ||
         kernel == "TriuForward" || kernel == "TriuBackward";
}

// Unmodified accelerator binary kernels compute `a_numel % b_numel` without
// checking for zero elements. Reject direct empty dispatches before reaching
// the backend; autograd ops short-circuit empty inputs first.
bool IsAcceleratorEmptyUnsafeBinaryKernel(std::string_view kernel) {
  return kernel == "AddForward" || kernel == "AddBackward" ||
         kernel == "SubForward" || kernel == "SubBackward" ||
         kernel == "MulForward" || kernel == "MulBackward" ||
         kernel == "DivForward" || kernel == "DivBackward" ||
         kernel == "EqualsForward" || kernel == "LtForward" ||
         kernel == "LeForward" || kernel == "GtForward" ||
         kernel == "GeForward" || kernel == "OrForward" ||
         kernel == "AndForward" || kernel == "MaskForward" ||
         kernel == "MaskBackward";
}

// Unmodified MACA pointer-array kernels (stack.maca, concat.maca, split.maca)
// enqueue asynchronous H2D copies from host vectors without synchronizing.
// Synchronizing the device stream immediately after return ensures completion
// before subsequent stream or host operations.
bool NeedsPostCallHostPtrSync(std::string_view kernel) {
  return kernel == "StackForward" || kernel == "StackBackward" ||
         kernel == "ConcatForward" || kernel == "ConcatBackward" ||
         kernel == "SplitBackward";
}

std::optional<uint64_t> BuiltinVoidKernelWritableMask(std::string_view kernel) {
  if (kernel == "Fill") {
    return uint64_t{1} << 0;
  }
  if (kernel == "LinearBackwardBiasOut") {
    return uint64_t{1} << 1;
  }
  if (kernel == "AccumulateGrad" || kernel == "EmbeddingBackwardOut") {
    return uint64_t{1} << 2;
  }
  if (kernel == "AdamAccumulateGrad") {
    return (uint64_t{1} << 1) | (uint64_t{1} << 2) | (uint64_t{1} << 3);
  }
  return std::nullopt;
}

struct TransparentStringHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept {
    return std::hash<std::string_view>{}(sv);
  }
  size_t operator()(const std::string &s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
};

struct VoidKernelContractRegistry {
  std::atomic<bool> has_dynamic_override{false};
  std::mutex mutex;
  std::unordered_map<std::string, uint64_t, TransparentStringHash,
                     std::equal_to<>>
      writable_masks;
};

VoidKernelContractRegistry &GetVoidKernelContractRegistry() {
  static VoidKernelContractRegistry registry;
  return registry;
}

std::optional<uint64_t> LookupVoidKernelWritableMask(std::string_view kernel) {
  auto &reg = GetVoidKernelContractRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto it = reg.writable_masks.find(kernel);
  if (it == reg.writable_masks.end()) {
    return BuiltinVoidKernelWritableMask(kernel);
  }
  return it->second;
}

}  // namespace

void RegisterVoidKernelWritableArgs(std::string_view kernel_name,
                                    uint64_t writable_arg_mask) {
  CHECK(!kernel_name.empty()) << "Void kernel name must not be empty";
  auto &reg = GetVoidKernelContractRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  reg.writable_masks[std::string(kernel_name)] = writable_arg_mask;
  // A new backend kernel needs its registered mask. It cannot
  // invalidate the precomputed masks of unrelated built-ins.
  if (BuiltinVoidKernelWritableMask(kernel_name).has_value()) {
    reg.has_dynamic_override.store(true, std::memory_order_release);
  }
}

KernelProfile BuildKernelProfile(std::string_view kernel_name,
                                 Device::DeviceType device_type) {
  KernelProfile profile;
  if (kernel_name.empty()) {
    return profile;
  }
  profile.check_uniform_dtype = RequiresUniformDtype(kernel_name);
  profile.cpu_fp32_only = device_type == Device::DeviceType::kCPU &&
                          IsCpuFloat32OnlyKernel(kernel_name);
  profile.reject_empty_operands =
      device_type != Device::DeviceType::kCPU &&
      IsAcceleratorEmptyUnsafeBinaryKernel(kernel_name);
  profile.sync_after_call = device_type == Device::DeviceType::kPrivateUse1 &&
                            NeedsPostCallHostPtrSync(kernel_name);
  profile.check_uniform_numel =
      kernel_name == "AccumulateGrad" || kernel_name == "AdamAccumulateGrad";
  profile.is_add_sub_backward =
      kernel_name == "AddBackward" || kernel_name == "SubBackward";
  if (device_type == Device::DeviceType::kPrivateUse1 &&
      (kernel_name == "MacaStridedRMSNormForward" ||
       kernel_name == "MacaPlainRotaryForward" ||
       kernel_name == "MacaPlainRotaryBackward" ||
       kernel_name == "MacaStridedRMSNormBackward")) {
    profile.strided_read = StridedReadPolicy::kNative;
  }
  if (device_type == Device::DeviceType::kCUDA) {
    if (kernel_name == "StridedRMSNormForward" ||
        kernel_name == "StridedRMSNormBackward") {
      profile.strided_read = StridedReadPolicy::kNative;
    } else if (SupportsCudaStridedRead(kernel_name)) {
      profile.strided_read = StridedReadPolicy::kCudaDescriptor;
    }
  }
  if (auto mask = BuiltinVoidKernelWritableMask(kernel_name);
      mask.has_value()) {
    profile.has_builtin_writable_mask = true;
    profile.builtin_writable_mask = *mask;
  }
  return profile;
}

bool CheckFastContiguousTensors(bool has_kernel_name,
                                Device::DeviceType expected_device_type,
                                bool check_uniform_dtype,
                                bool reject_empty_operands,
                                const std::shared_ptr<Tensor> *const *tensors,
                                size_t count) {
  bool has_first_device = false;
  Device first_device;
  bool has_first_dtype = false;
  DataType first_dtype = DataType::kFLOAT32;
  for (size_t i = 0; i < count; ++i) {
    const auto &tensor = *tensors[i];
    if (!tensor) {
      continue;
    }
    if (!tensor->IsContiguous()) {
      return false;
    }
    const Device dev = tensor->GetDevice();
    if (!has_first_device) {
      if (has_kernel_name && dev.type() != expected_device_type) {
        return false;
      }
      first_device = dev;
      has_first_device = true;
    } else if (!(first_device == dev)) {
      return false;
    }
    if (reject_empty_operands && tensor->NumElements() == 0) {
      return false;
    }
    if (check_uniform_dtype) {
      if (!has_first_dtype) {
        first_dtype = tensor->Dtype();
        has_first_dtype = true;
      } else if (first_dtype != tensor->Dtype()) {
        return false;
      }
    }
  }
  return true;
}

Scope::Scope(const std::string *kernel_name, Device::DeviceType device_type,
             bool returns_void)
    : Scope(kernel_name, device_type, returns_void,
            kernel_name ? BuildKernelProfile(*kernel_name, device_type)
                        : KernelProfile{}) {}

Scope::Scope(const std::string *kernel_name, Device::DeviceType device_type,
             bool returns_void, const KernelProfile &profile)
    : kernel_name_(kernel_name),
      device_type_(device_type),
      returns_void_(returns_void),
      profile_(profile) {}

Scope::~Scope() = default;

const char *Scope::name() const {
  return kernel_name_ ? kernel_name_->c_str() : "<unnamed>";
}

bool Scope::materialized() const { return !replaced_.empty(); }

bool Scope::IsWritableArg(int arg_index) const {
  if (!returns_void_) {
    return false;
  }
  CHECK(kernel_name_ != nullptr)
      << "Unnamed void kernel taking tensor arguments lacks a writable "
         "contract";
  uint64_t mask_value = 0;
  const auto &reg = GetVoidKernelContractRegistry();
  if (profile_.has_builtin_writable_mask &&
      !reg.has_dynamic_override.load(std::memory_order_acquire)) {
    mask_value = profile_.builtin_writable_mask;
  } else {
    const auto mask = LookupVoidKernelWritableMask(*kernel_name_);
    CHECK(mask.has_value())
        << name()
        << ": void kernel taking tensor arguments must register a "
           "writable-argument contract via RegisterVoidKernelWritableArgs";
    mask_value = *mask;
  }
  return arg_index >= 0 && arg_index < 64 &&
         ((mask_value >> static_cast<unsigned>(arg_index)) & uint64_t{1}) != 0;
}

void Scope::CheckDeviceAndDtype(const std::shared_ptr<Tensor> &tensor) {
  if (!tensor) {
    return;
  }
  const Device dev = tensor->GetDevice();
  if (!has_first_device_) {
    CHECK(!kernel_name_ || dev.type() == device_type_)
        << name() << ": tensor device does not match registered kernel device";
    first_device_ = dev;
    has_first_device_ = true;
  } else {
    CHECK(first_device_ == dev)
        << name() << ": all tensor arguments must be on the same device";
  }
  if (profile_.check_uniform_numel) {
    if (!has_first_numel_) {
      first_numel_ = tensor->NumElements();
      has_first_numel_ = true;
    } else {
      CHECK_EQ(first_numel_, tensor->NumElements())
          << name()
          << ": all tensor arguments must have matching element count";
    }
  }
  if (!profile_.check_uniform_dtype && !profile_.cpu_fp32_only) {
    return;
  }
  if (!has_first_dtype_) {
    first_dtype_ = tensor->Dtype();
    has_first_dtype_ = true;
    return;
  }
  CHECK(first_dtype_ == tensor->Dtype())
      << name() << ": all tensor arguments must share one dtype (got "
      << kDataTypeToDesc.at(first_dtype_) << " and "
      << kDataTypeToDesc.at(tensor->Dtype())
      << "); cast explicitly before calling the kernel";
}

void Scope::Prepare(int arg_index, std::shared_ptr<Tensor> &tensor) {
  if (!tensor) {
    return;
  }
  // Stage-A safety checks run BEFORE the contiguous fast path.
  CheckDeviceAndDtype(tensor);
  if (arg_index == 0 && profile_.is_add_sub_backward) {
    binary_grad_dims_ = &tensor->Dims();
  }
  if (profile_.reject_empty_operands) {
    CHECK_GT(tensor->NumElements(), 0)
        << name()
        << ": empty tensor cannot be dispatched directly to accelerator binary "
           "kernel (use autograd Tensor ops)";
  }
  const bool is_contiguous = tensor->IsContiguous();
  const bool writable = IsWritableArg(arg_index);
  if (writable) {
    tensor->CheckWritable(name());
    // Dense row-major tensors have strictly monotonic element addresses and
    // cannot exhibit internal overlap.
    if (!is_contiguous) {
      CHECK(!layout::HasInternalOverlap(tensor->Dims(), tensor->Strides()))
          << name() << ": writable argument " << arg_index
          << " has internal overlap (e.g. an Expand view); materialize it "
             "explicitly before writing";
    }
    writable_originals_.ForEach([&](const Tensor *other) {
      CHECK(!tensor->MayOverlap(*other))
          << name() << ": writable tensor arguments overlap";
    });
    writable_originals_.PushBack(tensor.get());
  }
  const bool direct_cuda =
      !is_contiguous && device_type_ == Device::DeviceType::kCUDA &&
      kernel_name_ && IsStridedViewMode() &&
      tensor->Dims().size() <= layout::kMaxFastStridedCopyRank;
  // Fill is a single-destination overwrite. Its argument already passed
  // the alias and overlap checks above. Finish bumps the shared version.
  const bool direct_fill =
      direct_cuda && writable && arg_index == 0 && *kernel_name_ == "Fill";
  // Read-only, layout-aware kernels consume the validated view directly.
  // A void signature must always go through the writable/alias contract.
  const bool native = profile_.strided_read == StridedReadPolicy::kNative;
  const bool direct_read =
      !is_contiguous && !returns_void_ &&
      (native || (direct_cuda &&
                  profile_.strided_read == StridedReadPolicy::kCudaDescriptor));
  if (!is_contiguous && LayoutDecisionStreaming()) {
    const auto reason = [&]() -> std::string_view {
      if (direct_fill) {
        return "cuda_strided_fill";
      }
      if (direct_read) {
        return native ? "kernel_profile" : "cuda_strided_read";
      }
      if (!kernel_name_) {
        return "unnamed_kernel";
      }
      if (device_type_ != Device::DeviceType::kCUDA) {
        return "backend_requires_contiguous";
      }
      if (tensor->Dims().size() > layout::kMaxFastStridedCopyRank) {
        return "rank_limit";
      }
      if (!direct_cuda) {
        return "legacy_mode";
      }
      if (returns_void_) {
        return writable ? "strided_write_not_supported" : "void_kernel_input";
      }
      return "kernel_requires_contiguous";
    };
    LayoutFeedback::TraceDecision({
        .kernel = name(),
        .arg_index = arg_index,
        .sizes = tensor->Dims(),
        .strides = tensor->Strides(),
        .storage_offset = tensor->StorageOffset(),
        .device_type = static_cast<int>(device_type_),
        .dtype = static_cast<int>(tensor->Dtype()),
        .writable = writable,
        .direct = direct_fill || direct_read,
        .reason = reason(),
    });
  }
  if (is_contiguous || direct_fill) {
    if (writable) {
      written_direct_.PushBack(tensor.get());
    } else if (returns_void_) {
      readonly_contiguous_.PushBack({&tensor, arg_index});
    }
    return;
  }
  if (direct_read) {
    return;
  }
  auto materialized = layout::MaterializeContiguous(
      tensor, LayoutEvent::kGateMaterialize, name(), arg_index);
  replaced_.push_back({tensor, materialized, arg_index, writable});
  tensor = std::move(materialized);
}

void Scope::Prepare(int arg_index,
                    std::vector<std::shared_ptr<Tensor>> &tensors) {
  for (auto &tensor : tensors) {
    Prepare(arg_index, tensor);
  }
}

void Scope::Prepare(int arg_index, std::vector<int64_t> &dims) {
  Prepare(arg_index, std::as_const(dims));
}

void Scope::Prepare(int arg_index, const std::vector<int64_t> &dims) {
  if (!profile_.is_add_sub_backward) {
    return;
  }
  for (auto dim : dims) {
    CHECK_GE(dim, 0) << name() << ": negative operand dimension";
    if (profile_.reject_empty_operands) {
      CHECK_GT(dim, 0) << name() << ": empty operand shape";
    }
  }
  CHECK(binary_grad_dims_) << name() << ": missing output gradient";
  if (arg_index == 1) {
    CHECK(dims == *binary_grad_dims_)
        << name() << ": first operand must match the output gradient";
  } else {
    CHECK(layout::IsOneWayBroadcastable(*binary_grad_dims_, dims))
        << name() << ": cannot broadcast second operand to output gradient";
  }
}

void Scope::FinalizeBeforeCall() {
  // Check CPU FP32-only constraint AFTER uniform-dtype validation across all
  // arguments so mixed-dtype calls consistently report the dtype mismatch.
  if (profile_.cpu_fp32_only && has_first_dtype_) {
    CHECK(first_dtype_ == DataType::kFLOAT32)
        << name() << ": CPU kernel supports FLOAT32 only (got "
        << kDataTypeToDesc.at(first_dtype_) << ")";
  }
  if (writable_originals_.Empty() || readonly_contiguous_.Empty()) {
    return;
  }
  // Stage any contiguous read-only argument that partially overlaps a writable
  // destination at a different offset/stride so in-place elementwise updates
  // cannot observe partially overwritten inputs.
  readonly_contiguous_.ForEach([&](ReadOnlySlot &ro) {
    auto &t = *ro.slot;
    if (!t) {
      return;
    }
    bool staged_already = false;
    writable_originals_.ForEach([&](const Tensor *dst) {
      if (staged_already || !t->MayOverlap(*dst)) {
        return;
      }
      // A scatter clears its output first, so even a full alias must be
      // staged. In-place elementwise kernels can read their own output.
      if (*kernel_name_ != "EmbeddingBackwardOut" &&
          t->StorageOffset() == dst->StorageOffset() &&
          t->Strides() == dst->Strides() && t->Dims() == dst->Dims()) {
        return;  // exact element-for-element self-alias is safe
      }
      auto staged = layout::CloneContiguous(t, /*record_feedback=*/true);
      replaced_.push_back({t, staged, ro.arg_index, /*writable=*/false});
      t = std::move(staged);
      staged_already = true;
    });
  });
}

void Scope::Finish() {
  if (profile_.sync_after_call && has_first_device_) {
    core::DeviceGuard guard(first_device_);
    auto *impl = core::GetDeviceGuardImpl(first_device_.type());
    impl->SynchronizeStream(impl->GetStream(first_device_));
  }
  if (!returns_void_) {
    return;
  }
  written_direct_.ForEach([](Tensor *dst) { dst->BumpVersion(); });
  for (auto &r : replaced_) {
    if (!r.writable) {
      continue;  // Never write back read-only inputs.
    }
    layout::StridedCopyWithEvent(*r.original, *r.materialized,
                                 LayoutEvent::kGateWriteBack, name(),
                                 r.arg_index);
  }
}

}  // namespace infini_train::kernel_guard
