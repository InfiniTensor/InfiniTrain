#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"
#include "infini_train/src/tensor_internal.h"

namespace infini_train {
namespace detail {

void CopyContiguousSameDevice(Tensor& dst, const Tensor& src) {
  const auto device = dst.GetDevice();
  core::DeviceGuard guard(device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  auto* stream = impl->GetStream(device);
  const auto copy = [&](void* out, const void* in) {
    impl->MemcpyAsync(out, in, dst.SizeInBytes(), core::MemcpyKind::kD2D,
                      stream);
  };
  if (TensorAccess::StorageRangesOverlap(dst, src)) {
    Tensor tmp(src.Dims(), src.Dtype(), device);
    copy(tmp.DataPtr(), src.DataPtr());
    copy(dst.DataPtr(), tmp.DataPtr());
  } else {
    copy(dst.DataPtr(), src.DataPtr());
  }
}

void CopyFromHost(core::DeviceGuardImpl* impl, Device device, void* dst,
                  const void* src, size_t bytes) {
  auto* stream = impl->GetStream(device);
  const bool staged = !device.IsCPU() && impl->StagesHostCopy(src);
  impl->MemcpyAsync(dst, src, bytes, core::MemcpyKind::kH2D, stream);
  if (!staged) impl->SynchronizeStream(stream);
}

}  // namespace detail

namespace {

void CheckInPlaceWriteAllowed(const Tensor& tensor, const char* op) {
  if (autograd::GradMode::IsEnabled() && tensor.requires_grad() &&
      !tensor.is_leaf()) {
    throw std::runtime_error(
        std::string(op) +
        ": cannot modify a non-leaf tensor or view that requires grad in grad "
        "mode");
  }
}

// Both tensors are nonempty and on the guarded device. Their storage spans
// cannot overlap, and all supported strides are nonnegative.
void CopyStridedViaHost(Tensor& dst, const Tensor& src, Device device) {
  const size_t n = dst.NumElements();
  const size_t item_size = kDataTypeToSize.at(dst.Dtype());
  const auto copy = [&](uint8_t* out, const uint8_t* in) {
    for (size_t i = 0; i < n; ++i)
      std::memcpy(out + dst.ElementOffset(i) * item_size,
                  in + src.ElementOffset(i) * item_size, item_size);
  };
  if (device.IsCPU()) {
    copy(static_cast<uint8_t*>(dst.DataPtr()),
         static_cast<const uint8_t*>(src.DataPtr()));
    return;
  }

  auto* impl = core::GetDeviceGuardImpl(device.type());
  auto* stream = impl->GetStream(device);
  const size_t src_span = (src.ElementOffset(n - 1) + 1) * item_size;
  const size_t dst_span = (dst.ElementOffset(n - 1) + 1) * item_size;
  const size_t bytes = dst.SizeInBytes();
  constexpr size_t kMinSpanLimit = 16 * 1024 * 1024;
  if (bytes <= std::numeric_limits<size_t>::max() / 4 &&
      std::max(src_span, dst_span) > std::max(4 * bytes, kMinSpanLimit)) {
    // Sparse slices can span an entire allocation. Copy only addressed
    // elements on the same stream, without staging the gaps on the host.
    auto* out = static_cast<uint8_t*>(dst.DataPtr());
    const auto* in = static_cast<const uint8_t*>(src.DataPtr());
    for (size_t i = 0; i < n; ++i) {
      impl->MemcpyAsync(out + dst.ElementOffset(i) * item_size,
                        in + src.ElementOffset(i) * item_size, item_size,
                        core::MemcpyKind::kD2D, stream);
    }
    return;
  }
  const auto download = [&](std::vector<uint8_t>& host, const Tensor& t) {
    impl->MemcpyAsync(host.data(), t.DataPtr(), host.size(),
                      core::MemcpyKind::kD2H, stream);
    impl->SynchronizeStream(stream);
  };
  std::vector<uint8_t> in(src_span);
  download(in, src);
  // A dense destination spans exactly n items. Preserve the bytes between
  // elements when scattering into a view of a larger allocation.
  std::vector<uint8_t> out(dst_span);
  if (!dst.IsContiguous()) download(out, dst);
  copy(out.data(), in.data());
  detail::CopyFromHost(impl, device, dst.DataPtr(), out.data(), out.size());
}

}  // namespace

void Tensor::Fill(Scalar value) {
  CheckInPlaceWriteAllowed(*this, "Fill");
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  const auto& kernel =
      Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  auto self = weak_from_this().lock();
  if (!self) {
    self = Detach();
  }
  kernel.Call<void>(self, value);
  BumpVersion();
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  Tensor new_tensor(dims_, dtype_, device);
  new_tensor.CopyFrom(*this);
  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == dtype_) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  const auto& kernel =
      Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto self = weak_from_this().lock();
  if (!self) self = Detach();
  auto new_tensor = *kernel.Call<std::shared_ptr<Tensor>>(self, dtype);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

void Tensor::CopyFrom(const Tensor& src) {
  if (Dtype() != src.Dtype())
    throw std::invalid_argument(
        "Tensor::CopyFrom dtype mismatch: dst=" + kDataTypeToDesc.at(Dtype()) +
        " src=" + kDataTypeToDesc.at(src.Dtype()));
  if (NumElements() != src.NumElements())
    throw std::invalid_argument("Tensor::CopyFrom element count mismatch");
  if (Dims() != src.Dims())
    throw std::invalid_argument("Tensor::CopyFrom shape mismatch");

  if (HasInternalOverlap())
    throw std::runtime_error("CopyFrom: overlapping destination");
  CheckInPlaceWriteAllowed(*this, "CopyFrom");
  if (this == &src) return;
  if (!IsContiguous() || !src.IsContiguous()) {
    if (TensorAccess::StorageRangesOverlap(*this, src)) {
      Tensor tmp(src.Dims(), src.Dtype(), src.GetDevice());
      tmp.CopyFrom(src);
      CopyFrom(tmp);
      return;
    }
    if (!NumElements()) {
      BumpVersion();
      return;
    }
    const Device dev = GetDevice();
    if (dev == src.GetDevice()) {
      core::DeviceGuard guard(dev);
      const auto& dispatcher = Dispatcher::Instance();
      const Dispatcher::LookupKey key{dev.type(), "StridedCopy"};
      const auto* kernel =
          dispatcher.HasKernel(key) ? &dispatcher.GetKernel(key) : nullptr;
      if (kernel && kernel->Capabilities().SupportsStridedArgument(0) &&
          kernel->Capabilities().SupportsStridedArgument(1) &&
          kernel->Capabilities().MutatesArgument(0) &&
          kernel->Capabilities().ArgumentMutability(1) ==
              ArgMutability::kReadOnly &&
          kernel->Capabilities().SupportsDtype(Dtype()) &&
          // Older backends may not mark the copy kernel as a materializer.
          (kernel->Capabilities().is_materialization_kernel ||
           src.IsContiguous() || !LayoutConfig::Forced())) {
        kernel->Call<void>(Detach(), src.Detach());
      } else {
        CopyStridedViaHost(*this, src, dev);
      }
      BumpVersion();
    } else if (!src.IsContiguous()) {
      Tensor packed(src.Dims(), src.Dtype(), src.GetDevice());
      packed.CopyFrom(src);
      CopyFrom(packed);
    } else {
      Tensor packed(Dims(), Dtype(), GetDevice());
      packed.CopyFrom(src);
      CopyFrom(packed);
    }
    return;
  }
  const size_t nbytes = SizeInBytes();
  if (nbytes == 0) {
    BumpVersion();
    return;
  }
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();

  if (dst_dev == src_dev) {
    detail::CopyContiguousSameDevice(*this, src);
  } else if (dst_dev.type() == Device::DeviceType::kCPU) {
    // D2H
    core::DeviceGuard guard(src_dev);
    auto* impl = core::GetDeviceGuardImpl(src_dev.type());
    auto* stream = impl->GetStream(src_dev);
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes, core::MemcpyKind::kD2H,
                      stream);
    impl->SynchronizeStream(stream);
  } else if (src_dev.type() == Device::DeviceType::kCPU) {
    // H2D
    core::DeviceGuard guard(dst_dev);
    auto* impl = core::GetDeviceGuardImpl(dst_dev.type());
    detail::CopyFromHost(impl, dst_dev, DataPtr(), src.DataPtr(), nbytes);
  } else {
    // Transfers on different devices use independent streams. Finish the
    // download before the destination starts reading the host staging buffer.
    Tensor cpu_tensor(dims_, dtype_, Device());
    {
      core::DeviceGuard guard(src_dev);
      auto* impl = core::GetDeviceGuardImpl(src_dev.type());
      auto* stream = impl->GetStream(src_dev);
      impl->MemcpyAsync(cpu_tensor.DataPtr(), src.DataPtr(), nbytes,
                        core::MemcpyKind::kD2H, stream);
      impl->SynchronizeStream(stream);
    }
    core::DeviceGuard guard(dst_dev);
    auto* impl = core::GetDeviceGuardImpl(dst_dev.type());
    detail::CopyFromHost(impl, dst_dev, DataPtr(), cpu_tensor.DataPtr(),
                         nbytes);
  }
  BumpVersion();
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor>& src) {
  if (!src) throw std::invalid_argument("Tensor::CopyFrom null source");
  CopyFrom(*src);
}

}  // namespace infini_train
