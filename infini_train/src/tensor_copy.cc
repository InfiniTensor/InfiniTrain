#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/composite_copy_internal.h"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/tensor_internal.h"
#include "infini_train/src/view_geometry.h"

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

#ifndef USE_CUDA
bool TryMaterializeViaSliceTranspose(Tensor& dst, const Tensor& src,
                                     Device device) {
  if (!dst.IsContiguous() || src.IsContiguous() ||
      dst.Dtype() == DataType::kBOOL || detail::InCompositeCopy()) {
    return false;
  }
  const auto dtype = dst.Dtype();
  const auto& dispatcher = Dispatcher::Instance();
  const auto has_kernel = [&](std::string_view name) {
    const Dispatcher::LookupKey key{device.type(), name};
    return dispatcher.HasKernel(key) &&
           dispatcher.GetKernel(key).Capabilities().SupportsDtype(dtype);
  };
  // Existing views can outlive a change of backend registration. In that
  // case Alias may reject the strided base or tail, so use block copies.
  if (!dispatcher.SupportsLayoutViews(device.type(), dtype) ||
      !has_kernel("SliceForward") || !has_kernel("TransposeForward")) {
    return false;
  }

  const auto check_dense = [&](const std::shared_ptr<Tensor>& t, size_t bytes) {
    if (!t || t->GetDevice() != device || t->Dtype() != dtype ||
        !t->IsContiguous() || t->SizeInBytes() != bytes) {
      throw std::runtime_error("Invalid dense result from composite copy");
    }
  };
  const auto& dims = src.Dims();
  const auto& src_strides = src.Strides();
  bool has_broadcast = false;
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] > 1 && src_strides[d] == 0) {
      has_broadcast = true;
      break;
    }
  }
  if (has_broadcast) {
    if (!has_kernel("RepeatInterleaveForward")) return false;
    auto base_dims = dims;
    for (size_t d = 0; d < dims.size(); ++d) {
      if (dims[d] > 1 && src_strides[d] == 0) base_dims[d] = 1;
    }
    auto base_view = TensorAccess::Alias(src, base_dims, src_strides);
    std::shared_ptr<Tensor> current;
    {
      autograd::NoGradGuard no_grad;
      if (base_view->IsContiguous()) {
        current = base_view;
      } else {
        current = std::make_shared<Tensor>(base_dims, dtype, device);
        current->CopyFrom(*base_view);
      }
      detail::ScopedCompositeCopyGuard copy_guard;
      for (size_t d = 0; d < dims.size(); ++d) {
        if (dims[d] > 1 && src_strides[d] == 0) {
          current = dispatcher.Call<std::shared_ptr<Tensor>>(
              {device.type(), "RepeatInterleaveForward"}, current, dims[d],
              static_cast<int64_t>(d));
          base_dims[d] = dims[d];
          if (!current || current->Dims() != base_dims ||
              current->GetDevice() != device || current->Dtype() != dtype ||
              !current->IsContiguous()) {
            throw std::runtime_error("Invalid RepeatInterleaveForward result");
          }
        }
      }
    }
    check_dense(current, dst.SizeInBytes());
    detail::CopyContiguousSameDevice(dst, *current);
    return true;
  }

  std::vector<int64_t> ext;
  std::vector<int64_t> str;
  ext.reserve(dims.size());
  str.reserve(dims.size());
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] <= 1) continue;
    if (src_strides[d] <= 0) return false;
    if (!ext.empty()) {
      int64_t merged_stride = 0;
      if (!__builtin_mul_overflow(dims[d], src_strides[d], &merged_stride) &&
          str.back() == merged_stride) {
        int64_t merged_ext = 0;
        if (!__builtin_mul_overflow(ext.back(), dims[d], &merged_ext)) {
          ext.back() = merged_ext;
          str.back() = src_strides[d];
          continue;
        }
      }
    }
    ext.push_back(dims[d]);
    str.push_back(src_strides[d]);
  }
  const size_t r = ext.size();
  if (r == 0 || r > 8) return false;

  std::vector<size_t> perm(r);
  for (size_t i = 0; i < r; ++i) perm[i] = i;
  std::sort(perm.begin(), perm.end(),
            [&](size_t a, size_t b) { return str[a] > str[b]; });
  bool needs_transpose = false;
  for (size_t i = 0; i < r; ++i) {
    if (i + 1 < r && str[perm[i]] <= str[perm[i + 1]]) return false;
    if (perm[i] != i) needs_transpose = true;
  }

  std::vector<int64_t> ext_p(r), str_p(r), window_dims(r), window_strides(r);
  std::vector<int64_t> starts(r, 0), ends(r), steps(r);
  for (size_t i = 0; i < r; ++i) {
    ext_p[i] = ext[perm[i]];
    str_p[i] = str[perm[i]];
  }
  window_strides[r - 1] = 1;
  steps[r - 1] = str_p[r - 1];
  int64_t span_last = 0;
  if (__builtin_mul_overflow(ext_p[r - 1] - 1, steps[r - 1], &span_last)) {
    return false;
  }
  if (__builtin_add_overflow(span_last, 1, &ends[r - 1])) return false;
  for (size_t i = r - 1; i-- > 0;) {
    if (str_p[i] % window_strides[i + 1] != 0) return false;
    window_dims[i + 1] = str_p[i] / window_strides[i + 1];
    if (window_dims[i + 1] < ends[i + 1]) return false;
    window_strides[i] = str_p[i];
    steps[i] = 1;
    ends[i] = ext_p[i];
  }
  // With one remaining axis, the outer axis is also the stepped axis.
  window_dims[0] = ends[0];

  int64_t window_numel_i64 = 0;
  if (__builtin_mul_overflow(window_dims[0], window_strides[0],
                             &window_numel_i64) ||
      window_numel_i64 <= 0) {
    return false;
  }
  const size_t item_size = kDataTypeToSize.at(dtype);
  const size_t window_numel = static_cast<size_t>(window_numel_i64);
  size_t window_bytes = 0;
  if (__builtin_mul_overflow(window_numel, item_size, &window_bytes)) {
    return false;
  }
  constexpr size_t kMinSparseByteFloor = 4 * 1024 * 1024;
  const size_t dst_bytes_total = dst.SizeInBytes();
  if (dst_bytes_total <= std::numeric_limits<size_t>::max() / 8 &&
      window_bytes >
          std::max<size_t>(8 * dst_bytes_total, kMinSparseByteFloor)) {
    return false;
  }
  // A forked alias may only address its own span, even when the underlying
  // allocation contains more rows or sibling projections.
  const size_t capacity_elems = src.ElementOffset(src.NumElements() - 1) + 1;

  autograd::NoGradGuard no_grad;
  detail::ScopedCompositeCopyGuard copy_guard;
  std::shared_ptr<Tensor> current;
  if (window_numel <= capacity_elems) {
    auto window = TensorAccess::Alias(src, window_dims, window_strides);
    bool needs_slice = false;
    for (size_t i = 0; i < r; ++i) {
      if (ends[i] != window_dims[i] || steps[i] != 1) {
        needs_slice = true;
        break;
      }
    }
    current = needs_slice ? dispatcher.Call<std::shared_ptr<Tensor>>(
                                {device.type(), "SliceForward"}, window, starts,
                                ends, steps)
                          : window;
  } else if (ext_p[0] > 1) {
    const size_t head_window_numel = window_numel - window_strides[0];
    if (head_window_numel > capacity_elems) return false;
    auto head_window_dims = window_dims;
    head_window_dims[0] = ext_p[0] - 1;
    auto head_ends = ends;
    head_ends[0] = ext_p[0] - 1;
    auto head_window =
        TensorAccess::Alias(src, head_window_dims, window_strides);
    bool head_needs_slice = false;
    for (size_t i = 0; i < r; ++i) {
      if (head_ends[i] != head_window_dims[i] || steps[i] != 1) {
        head_needs_slice = true;
        break;
      }
    }
    auto head = head_needs_slice ? dispatcher.Call<std::shared_ptr<Tensor>>(
                                       {device.type(), "SliceForward"},
                                       head_window, starts, head_ends, steps)
                                 : head_window;
    auto tail_dims = ext_p;
    tail_dims[0] = 1;
    const RelativeElementOffset tail_offset{head_window_numel};
    auto tail_view = TensorAccess::Alias(src, tail_dims, str_p, tail_offset);
    Tensor tail_dense(tail_dims, dtype, device);
    tail_dense.CopyFrom(*tail_view);

    auto* impl = core::GetDeviceGuardImpl(device.type());
    auto* stream = impl->GetStream(device);
    const size_t head_bytes = dst_bytes_total - tail_dense.SizeInBytes();
    check_dense(head, head_bytes);
    if (!needs_transpose) {
      auto* out_ptr = static_cast<uint8_t*>(dst.DataPtr());
      impl->MemcpyAsync(out_ptr, head->DataPtr(), head_bytes,
                        core::MemcpyKind::kD2D, stream);
      impl->MemcpyAsync(out_ptr + head_bytes, tail_dense.DataPtr(),
                        tail_dense.SizeInBytes(), core::MemcpyKind::kD2D,
                        stream);
      return true;
    }
    current = std::make_shared<Tensor>(ext_p, dtype, device);
    auto* cur_ptr = static_cast<uint8_t*>(current->DataPtr());
    impl->MemcpyAsync(cur_ptr, head->DataPtr(), head_bytes,
                      core::MemcpyKind::kD2D, stream);
    impl->MemcpyAsync(cur_ptr + head_bytes, tail_dense.DataPtr(),
                      tail_dense.SizeInBytes(), core::MemcpyKind::kD2D, stream);
  } else {
    return false;
  }

  // A same-sized but incorrectly shaped result must not be passed to the
  // next transpose with axis indices calculated for a different rank.
  const auto check_current = [&] {
    check_dense(current, dst_bytes_total);
    if (current->Dims() != ext_p) {
      throw std::runtime_error("Invalid shape from composite copy");
    }
  };
  check_current();
  auto cur_order = perm;
  for (size_t target = 0; target < r; ++target) {
    if (cur_order[target] == target) continue;
    size_t pos = target + 1;
    while (pos < r && cur_order[pos] != target) ++pos;
    CHECK_LT(pos, r);
    current = dispatcher.Call<std::shared_ptr<Tensor>>(
        {device.type(), "TransposeForward"}, current,
        static_cast<int64_t>(target), static_cast<int64_t>(pos));
    std::swap(cur_order[target], cur_order[pos]);
    std::swap(ext_p[target], ext_p[pos]);
    check_current();
  }
  detail::CopyContiguousSameDevice(dst, *current);
  return true;
}

void CopyStridedOnDevice(Tensor& dst, const Tensor& src, Device device) {
  if (device.IsCPU()) {
    CopyStridedViaHost(dst, src, device);
    return;
  }
  const size_t n = dst.NumElements();
  const size_t item_size = kDataTypeToSize.at(dst.Dtype());
  const auto& dims = dst.Dims();
  const auto& src_strides = src.Strides();
  const auto& dst_strides = dst.Strides();

  size_t block_elems = 1;
  for (size_t i = dims.size(); i-- > 0;) {
    if (dims[i] == 1) continue;
    if (src_strides[i] != static_cast<int64_t>(block_elems) ||
        dst_strides[i] != static_cast<int64_t>(block_elems)) {
      break;
    }
    block_elems *= static_cast<size_t>(dims[i]);
  }
  const size_t outer_segments = n / block_elems;
  constexpr size_t kSmallSegmentLimit = 256;
  if (outer_segments > kSmallSegmentLimit &&
      TryMaterializeViaSliceTranspose(dst, src, device)) {
    return;
  }

  auto* impl = core::GetDeviceGuardImpl(device.type());
  auto* stream = impl->GetStream(device);
  auto* out = static_cast<uint8_t*>(dst.DataPtr());
  const auto* in = static_cast<const uint8_t*>(src.DataPtr());
  const size_t block_bytes = block_elems * item_size;
  for (size_t i = 0; i < n; i += block_elems) {
    impl->MemcpyAsync(out + dst.ElementOffset(i) * item_size,
                      in + src.ElementOffset(i) * item_size, block_bytes,
                      core::MemcpyKind::kD2D, stream);
  }
}
#endif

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
#ifndef USE_CUDA
        CopyStridedOnDevice(*this, src, dev);
#else
        CopyStridedViaHost(*this, src, dev);
#endif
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
