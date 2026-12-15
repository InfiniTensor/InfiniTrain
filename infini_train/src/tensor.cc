#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train {
namespace {

std::shared_ptr<Tensor> MakeAliasViewPtr(const Tensor &t) {
  return std::make_shared<Tensor>(t.Impl(), false);
}

void ComputeSpanBounds(const Tensor &t, int64_t *min_elem, int64_t *max_elem) {
  const auto &dims = t.Dims();
  const auto &strides = t.Strides();
  int64_t min_off = t.StorageOffset();
  int64_t max_off = t.StorageOffset();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1) {
      max_off += (dims[i] - 1) * strides[i];
    }
  }
  *min_elem = min_off;
  *max_elem = max_off;
}

void CopyViaCpuStrided(const Tensor &src, const Tensor &dst) {
  const Device dev = src.GetDevice();
  const DataType dtype = src.Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  core::DeviceGuard guard(dev);
  auto *impl = core::GetDeviceGuardImpl(dev.type());
  auto *stream = impl->GetStream(dev);

  // Copy only the bounding storage span for src from device to host.
  int64_t src_min = 0, src_max = 0;
  ComputeSpanBounds(src, &src_min, &src_max);
  const int64_t src_span_elems = src_max - src_min + 1;
  auto cpu_src_storage = std::make_shared<StorageImpl>(
      Device(), static_cast<size_t>(src_span_elems) * elem_size);
  impl->MemcpyAsync(cpu_src_storage->DataPtr(),
                    static_cast<const uint8_t *>(src.Storage()->DataPtr()) +
                        static_cast<size_t>(src_min) * elem_size,
                    cpu_src_storage->Size(), core::MemcpyKind::kD2H, stream);
  impl->SynchronizeStream(stream);

  auto cpu_src = std::make_shared<Tensor>(
      cpu_src_storage, src.StorageOffset() - src_min, src.Dims(), src.Strides(),
      dtype);

  if (dst.IsContiguous()) {
    auto cpu_dst = std::make_shared<Tensor>(dst.Dims(), dtype, Device());
    Dispatcher::Instance().Call<void>({Device::DeviceType::kCPU, "StridedCopy"},
                                      cpu_src, cpu_dst);
    impl->MemcpyAsync(const_cast<void *>(dst.DataPtr()), cpu_dst->DataPtr(),
                      dst.SizeInBytes(), core::MemcpyKind::kH2D, stream);
    impl->SynchronizeStream(stream);
    return;
  }

  int64_t dst_min = 0, dst_max = 0;
  ComputeSpanBounds(dst, &dst_min, &dst_max);
  const int64_t dst_span_elems = dst_max - dst_min + 1;
  auto cpu_dst_storage = std::make_shared<StorageImpl>(
      Device(), static_cast<size_t>(dst_span_elems) * elem_size);
  impl->MemcpyAsync(cpu_dst_storage->DataPtr(),
                    static_cast<const uint8_t *>(dst.Storage()->DataPtr()) +
                        static_cast<size_t>(dst_min) * elem_size,
                    cpu_dst_storage->Size(), core::MemcpyKind::kD2H, stream);
  impl->SynchronizeStream(stream);

  auto cpu_dst = std::make_shared<Tensor>(
      cpu_dst_storage, dst.StorageOffset() - dst_min, dst.Dims(), dst.Strides(),
      dtype);
  Dispatcher::Instance().Call<void>({Device::DeviceType::kCPU, "StridedCopy"},
                                    cpu_src, cpu_dst);
  impl->MemcpyAsync(
      static_cast<uint8_t *>(const_cast<StorageImpl *>(dst.Storage().get())
                                 ->DataPtr()) +
          static_cast<size_t>(dst_min) * elem_size,
      cpu_dst_storage->DataPtr(), cpu_dst_storage->Size(),
      core::MemcpyKind::kH2D, stream);
  impl->SynchronizeStream(stream);
}

void CopySameDeviceStrided(const Tensor &src, Tensor *dst) {
  if (src.NumElements() == 0) {
    return;
  }
  const Device dev = dst->GetDevice();
  if (src.IsContiguous() && dst->IsContiguous()) {
    core::DeviceGuard guard(dev);
    auto *impl = core::GetDeviceGuardImpl(dev.type());
    impl->MemcpyAsync(dst->DataPtr(), src.DataPtr(), dst->SizeInBytes(),
                      core::MemcpyKind::kD2D, impl->GetStream(dev));
    return;
  }

  if (Dispatcher::Instance().HasKernel({dev.type(), "StridedCopy"})) {
    Dispatcher::Instance().Call<void>({dev.type(), "StridedCopy"},
                                      MakeAliasViewPtr(src),
                                      MakeAliasViewPtr(*dst));
    return;
  }

  // Fallback for PrivateUse1 backends without a registered StridedCopy kernel.
  if (dst->IsContiguous()) {
    if (auto materialized = TryMaterializeContiguousOnDevice(src)) {
      core::DeviceGuard guard(dev);
      auto *impl = core::GetDeviceGuardImpl(dev.type());
      impl->MemcpyAsync(dst->DataPtr(), materialized->DataPtr(),
                        dst->SizeInBytes(), core::MemcpyKind::kD2D,
                        impl->GetStream(dev));
      return;
    }
  }

  // Fast path: when trailing dims are contiguous in both src and dst and there
  // are few outer chunks, copy chunks directly on device via MemcpyAsync(kD2D).
  const auto &dims = src.Dims();
  const auto &s_str = src.Strides();
  const auto &d_str = dst->Strides();
  if (!src.Impl()->HasBroadcastStride() && !dst->Impl()->HasBroadcastStride() &&
      !dims.empty()) {
    int64_t contig_elems = 1;
    int split_dim = static_cast<int>(dims.size()) - 1;
    while (split_dim >= 0 && s_str[split_dim] == contig_elems &&
           d_str[split_dim] == contig_elems) {
      contig_elems *= dims[split_dim];
      --split_dim;
    }
    const int64_t num_chunks =
        contig_elems > 0 ? static_cast<int64_t>(src.NumElements()) / contig_elems
                         : 0;
    if (contig_elems > 0 && num_chunks > 0 && num_chunks <= 16) {
      core::DeviceGuard guard(dev);
      auto *impl = core::GetDeviceGuardImpl(dev.type());
      auto *stream = impl->GetStream(dev);
      const size_t elem_size = kDataTypeToSize.at(src.Dtype());
      const size_t chunk_bytes = static_cast<size_t>(contig_elems) * elem_size;
      const int outer_ndim = split_dim + 1;
      std::vector<int64_t> idx(outer_ndim, 0);
      for (int64_t c = 0; c < num_chunks; ++c) {
        int64_t s_off = 0, d_off = 0;
        for (int d = 0; d < outer_ndim; ++d) {
          s_off += idx[d] * s_str[d];
          d_off += idx[d] * d_str[d];
        }
        impl->MemcpyAsync(
            static_cast<uint8_t *>(dst->DataPtr()) +
                static_cast<size_t>(d_off) * elem_size,
            static_cast<const uint8_t *>(src.DataPtr()) +
                static_cast<size_t>(s_off) * elem_size,
            chunk_bytes, core::MemcpyKind::kD2D, stream);
        for (int d = outer_ndim - 1; d >= 0; --d) {
          if (++idx[d] < dims[d]) {
            break;
          }
          idx[d] = 0;
        }
      }
      return;
    }
  }

  CopyViaCpuStrided(src, *dst);
}

}  // namespace

PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : impl_(std::make_shared<TensorImpl>(dims, dtype, device)),
      requires_grad_(requires_grad) {}

Tensor::Tensor(std::shared_ptr<TensorImpl> impl, bool requires_grad)
    : impl_(std::move(impl)), requires_grad_(requires_grad) {}

Tensor::Tensor(std::shared_ptr<StorageImpl> storage, int64_t storage_offset,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides, DataType dtype,
               bool requires_grad)
    : impl_(std::make_shared<TensorImpl>(std::move(storage), storage_offset,
                                         dims, strides, dtype)),
      requires_grad_(requires_grad) {}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : is_expert_parallel_(tensor.is_expert_parallel_),
      sequence_parallel_(tensor.sequence_parallel_) {
  const DataType dtype = tensor.Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  CHECK_EQ(offset % elem_size, 0)
      << "Byte offset (" << offset << ") must be aligned to element size ("
      << elem_size << ").";
  const int64_t elem_offset =
      tensor.StorageOffset() + static_cast<int64_t>(offset / elem_size);
  if (offset == 0 && dims == tensor.Dims()) {
    impl_ = tensor.impl_;
  } else {
    CHECK(tensor.IsContiguous())
        << "Constructing reshaped offset alias requires contiguous source "
           "tensor.";
    impl_ = std::make_shared<TensorImpl>(
        tensor.Storage(), elem_offset, dims,
        TensorImpl::ComputeContiguousStrides(dims), dtype);
  }
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : impl_(std::make_shared<TensorImpl>(dims, dtype, device)) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->MemcpyAsync(impl_->DataPtr(), data, impl_->SizeInBytes(),
                    device.type() == Device::DeviceType::kCPU
                        ? core::MemcpyKind::kD2D
                        : core::MemcpyKind::kH2D,
                    impl->GetStream(device));
}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data) {
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  CHECK(tensor.IsContiguous()) << "Tensor::SetData expects contiguous source.";

  const size_t elem_size = kDataTypeToSize.at(Dtype());
  CHECK_EQ(offset % elem_size, 0);
  const int64_t new_offset =
      tensor.StorageOffset() + static_cast<int64_t>(offset / elem_size);

  if (preserve_data) {
    // Create a view of original tensor buffer
    auto new_tensor = Tensor(tensor, offset, Dims());
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  impl_ = std::make_shared<TensorImpl>(
      tensor.Storage(), new_offset, Dims(),
      TensorImpl::ComputeContiguousStrides(Dims()), Dtype());
}

const std::shared_ptr<TensorImpl> &Tensor::Impl() const { return impl_; }

const std::shared_ptr<StorageImpl> &Tensor::Storage() const {
  return impl_->Storage();
}

Device Tensor::GetDevice() const { return impl_->GetDevice(); }

void *Tensor::DataPtr() { return impl_->DataPtr(); }

const void *Tensor::DataPtr() const { return impl_->DataPtr(); }

size_t Tensor::SizeInBytes() const { return impl_->SizeInBytes(); }

const std::vector<int64_t> &Tensor::Dims() const { return impl_->Sizes(); }

const std::vector<int64_t> &Tensor::Sizes() const { return impl_->Sizes(); }

const std::vector<int64_t> &Tensor::Strides() const { return impl_->Strides(); }

int64_t Tensor::StorageOffset() const { return impl_->StorageOffset(); }

size_t Tensor::NumElements() const {
  return static_cast<size_t>(impl_->NumElements());
}

DataType Tensor::Dtype() const { return impl_->Dtype(); }

bool Tensor::IsSameStorage(const Tensor &other) const {
  return impl_ && other.impl_ &&
         impl_->Storage().get() == other.impl_->Storage().get();
}

bool Tensor::IsSameStorage(const std::shared_ptr<Tensor> &other) const {
  return other && IsSameStorage(*other);
}

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(impl_, false);
}

void Tensor::Fill(Scalar value) {
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  if (!IsContiguous() && device.type() == Device::DeviceType::kPrivateUse1) {
    FeedbackManager::Instance().Record(FeedbackEvent{
        .op_name = "Fill",
        .device_type = device.type(),
        .status = StrideSupportStatus::kFallbackContiguous,
        .reason = FallbackReason::kBackendUnsupportedLayout,
        .tensor_role = "inplace_target",
        .dims = Dims(),
        .strides = Strides(),
        .storage_offset = StorageOffset(),
        .is_contiguous = false,
        .detail = "PrivateUse1 Fill materialized via temporary buffer + "
                  "strided copy",
    });
    auto tmp = std::make_shared<Tensor>(Dims(), Dtype(), device);
    tmp->Fill(value);
    CopyFrom(*tmp);
    return;
  }
  if (!IsContiguous()) {
    FeedbackManager::Instance().RecordNativeStride(
        "Fill", device.type(), *this, "self",
        "Native strided Fill execution");
  }
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
  Storage()->BumpVersion();
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous()) << "EigenMatrix requires contiguous tensor.";
  const auto &dims = Dims();
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous()) << "EigenVector requires contiguous tensor.";
  const auto &dims = Dims();
  CHECK_EQ(dims.size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims[0]);
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = GetDevice();
  if (device == buffer_device) {
    Tensor new_tensor(impl_, requires_grad_);
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_shared<Tensor>(grad_->Impl(), grad_->requires_grad());
    }
    return new_tensor;
  }

  std::shared_ptr<Tensor> src_contig =
      IsContiguous() ? MakeAliasViewPtr(*this) : nullptr;
  if (!src_contig) {
    src_contig = std::make_shared<Tensor>(Dims(), Dtype(), buffer_device);
    CopySameDeviceStrided(*this, src_contig.get());
  }

  Tensor new_tensor(Dims(), Dtype(), device);
  if (device.type() == Device::DeviceType::kCPU) {
    // D2H
    core::DeviceGuard guard(buffer_device);
    auto impl = core::GetDeviceGuardImpl(buffer_device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), src_contig->DataPtr(),
                      SizeInBytes(), core::MemcpyKind::kD2H,
                      impl->GetStream(buffer_device));
  } else if (buffer_device.type() == Device::DeviceType::kCPU) {
    // H2D
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *stream = impl->GetStream(device);
    impl->MemcpyAsync(new_tensor.DataPtr(), src_contig->DataPtr(),
                      SizeInBytes(), core::MemcpyKind::kH2D, stream);
    if (!IsContiguous()) {
      impl->SynchronizeStream(stream);
    }
  } else {
    // P2P
    Tensor cpu_tensor = src_contig->To(Device());
    core::DeviceGuard guard(buffer_device);
    auto *impl = core::GetDeviceGuardImpl(buffer_device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), cpu_tensor.DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kH2D, impl->GetStream(buffer_device));
  }

  if (grad_) {
    new_tensor.grad_ = std::make_shared<Tensor>(grad_->To(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == Dtype()) {
    Tensor new_tensor(impl_, requires_grad_);
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_shared<Tensor>(grad_->Impl(), grad_->requires_grad());
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  auto input_for_cast = MakeAliasViewPtr(*this);
  bool preserve_perm_layout = false;
  if (device.type() == Device::DeviceType::kPrivateUse1 && !IsContiguous()) {
    // Check whether this view is a compact permutation of a contiguous storage
    // span (no gaps, no broadcast). Elementwise Cast commutes with any pure
    // permutation, so we can cast the compact 1D storage span directly on
    // device and re-wrap the output with the original (dims, strides).
    const auto &dims = Dims();
    const auto &strides = Strides();
    const int64_t numel = static_cast<int64_t>(NumElements());
    if (numel > 0 && StorageOffset() >= 0 && !impl_->HasBroadcastStride()) {
      std::vector<int64_t> eff_dims;
      std::vector<int64_t> eff_strides;
      bool valid = true;
      for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] <= 1) {
          continue;
        }
        if (strides[i] <= 0) {
          valid = false;
          break;
        }
        eff_dims.push_back(dims[i]);
        eff_strides.push_back(strides[i]);
      }
      if (valid && !eff_dims.empty()) {
        std::vector<size_t> order(eff_dims.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          return eff_strides[a] > eff_strides[b];
        });
        bool is_compact_perm = (eff_strides[order.back()] == 1);
        for (size_t i = order.size() - 1; is_compact_perm && i > 0; --i) {
          if (eff_strides[order[i - 1]] !=
              eff_dims[order[i]] * eff_strides[order[i]]) {
            is_compact_perm = false;
          }
        }
        if (is_compact_perm) {
          preserve_perm_layout = true;
          input_for_cast = std::make_shared<Tensor>(
              Storage(), StorageOffset(), std::vector<int64_t>{numel},
              std::vector<int64_t>{1}, Dtype());
          FeedbackManager::Instance().RecordNativeStride(
              "Cast", device.type(), *this, "input",
              "Layout-preserving compact-permutation Cast");
        }
      }
    }
    if (!preserve_perm_layout) {
      input_for_cast = FeedbackManager::Instance().EnsureContiguous(
          input_for_cast, "Cast", "input",
          FallbackReason::kBackendUnsupportedLayout,
          "PrivateUse1 Cast requires contiguous input");
    }
  } else if (device.type() == Device::DeviceType::kCUDA &&
             Dims().size() > 8 && !IsContiguous()) {
    input_for_cast = FeedbackManager::Instance().EnsureContiguous(
        input_for_cast, "Cast", "input",
        FallbackReason::kRankOrDimExceedsKernelLimit,
        "CUDA Cast strided kernel supports at most 8 dims");
  } else if (!IsContiguous()) {
    FeedbackManager::Instance().RecordNativeStride(
        "Cast", device.type(), *input_for_cast, "input",
        "Native strided Cast execution");
  }
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto cast_result = kernel.Call<std::shared_ptr<Tensor>>(input_for_cast, dtype);
  Tensor new_tensor = preserve_perm_layout
                          ? Tensor(cast_result->Storage(), /*storage_offset=*/0,
                                   Dims(), Strides(), dtype)
                          : *cast_result;

  if (grad_) {
    new_tensor.grad_ = std::make_shared<Tensor>(grad_->To(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

void Tensor::CopyFrom(const Tensor &src) {
  CHECK(Dtype() == src.Dtype())
      << "Tensor::CopyFrom dtype mismatch: dst=" << static_cast<int>(Dtype())
      << " src=" << static_cast<int>(src.Dtype());
  CHECK_EQ(NumElements(), src.NumElements())
      << "Tensor::CopyFrom element count mismatch";
  CHECK(Dims() == src.Dims()) << "Tensor::CopyFrom shape mismatch";

  const size_t nbytes = SizeInBytes();
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();

  if (dst_dev == src_dev) {
    CopySameDeviceStrided(src, this);
  } else if (dst_dev.type() == Device::DeviceType::kCPU) {
    // D2H
    std::shared_ptr<Tensor> src_contig =
        src.IsContiguous() ? MakeAliasViewPtr(src) : nullptr;
    if (!src_contig) {
      src_contig = std::make_shared<Tensor>(Dims(), Dtype(), src_dev);
      CopySameDeviceStrided(src, src_contig.get());
    }
    if (IsContiguous()) {
      core::DeviceGuard guard(src_dev);
      auto *impl = core::GetDeviceGuardImpl(src_dev.type());
      impl->MemcpyAsync(DataPtr(), src_contig->DataPtr(), nbytes,
                        core::MemcpyKind::kD2H, impl->GetStream(src_dev));
    } else {
      Tensor cpu_tmp(Dims(), Dtype(), Device());
      core::DeviceGuard guard(src_dev);
      auto *impl = core::GetDeviceGuardImpl(src_dev.type());
      impl->MemcpyAsync(cpu_tmp.DataPtr(), src_contig->DataPtr(), nbytes,
                        core::MemcpyKind::kD2H, impl->GetStream(src_dev));
      impl->SynchronizeStream(impl->GetStream(src_dev));
      CopySameDeviceStrided(cpu_tmp, this);
    }
  } else if (src_dev.type() == Device::DeviceType::kCPU) {
    // H2D
    const bool created_tmp = !src.IsContiguous();
    std::shared_ptr<Tensor> src_contig =
        created_tmp ? std::make_shared<Tensor>(Dims(), Dtype(), Device())
                    : MakeAliasViewPtr(src);
    if (created_tmp) {
      CopySameDeviceStrided(src, src_contig.get());
    }
    if (IsContiguous()) {
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      auto *stream = impl->GetStream(dst_dev);
      impl->MemcpyAsync(DataPtr(), src_contig->DataPtr(), nbytes,
                        core::MemcpyKind::kH2D, stream);
      if (created_tmp) {
        impl->SynchronizeStream(stream);
      }
    } else {
      Tensor dev_tmp(Dims(), Dtype(), dst_dev);
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      auto *stream = impl->GetStream(dst_dev);
      impl->MemcpyAsync(dev_tmp.DataPtr(), src_contig->DataPtr(), nbytes,
                        core::MemcpyKind::kH2D, stream);
      if (created_tmp) {
        impl->SynchronizeStream(stream);
      }
      CopySameDeviceStrided(dev_tmp, this);
    }
  } else {
    // P2P
    Tensor cpu_tensor(Dims(), Dtype(), Device());
    cpu_tensor.CopyFrom(src);
    CopyFrom(cpu_tensor);
  }
  Storage()->BumpVersion();
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

// operator overloading
std::shared_ptr<Tensor> Tensor::Equals(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Equals>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Equals(float scalar) {
  return std::make_shared<autograd::EqualsScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Lt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(float scalar) {
  return std::make_shared<autograd::LtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Gt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(float scalar) {
  return std::make_shared<autograd::GtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Le(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Le>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Le(float scalar) {
  return std::make_shared<autograd::LeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Ge>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(float scalar) {
  return std::make_shared<autograd::GeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::And(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::And>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Or(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Or>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Add>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(float scalar) {
  return std::make_shared<autograd::AddScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sub(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Sub>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Mul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(float scalar) {
  return std::make_shared<autograd::MulScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Div(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Div>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Neg() {
  return std::make_shared<autograd::Neg>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reciprocal() {
  return std::make_shared<autograd::Reciprocal>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sin() {
  return std::make_shared<autograd::Sin>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Cos() {
  return std::make_shared<autograd::Cos>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Tanh() {
  return std::make_shared<autograd::Tanh>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Pow(float exponent) {
  return std::make_shared<autograd::Pow>(exponent)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Rsqrt() {
  return std::make_shared<autograd::Rsqrt>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Exp() {
  return std::make_shared<autograd::Exp>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Log() {
  return std::make_shared<autograd::Log>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Mean(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Mean>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sum(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Sum>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Min(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Min>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Max(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Max>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(int split_size, int dim) {
  if (dim < 0) {
    dim += static_cast<int>(Dims().size());
  }
  return std::make_shared<autograd::Split>(split_size, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &split_sizes, int dim) {
  if (dim < 0) {
    dim += static_cast<int>(Dims().size());
  }
  return std::make_shared<autograd::Split>(split_sizes, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks, int dim) {
  CHECK_GT(chunks, 0) << "Chunk count must be > 0.";
  const auto &dims = Dims();
  if (dim < 0) {
    dim += static_cast<int>(dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int>(dims.size()));
  const int64_t dim_size = dims[dim];
  const int64_t split_size =
      dim_size == 0 ? 1 : std::max<int64_t>(1, (dim_size + chunks - 1) / chunks);
  if (dim_size == 0) {
    std::vector<int64_t> zero_sizes(static_cast<size_t>(chunks), 0);
    return Split(zero_sizes, dim);
  }
  return Split(split_size, dim);
}

std::shared_ptr<Tensor> Tensor::Gather(int dim,
                                       const std::shared_ptr<Tensor> &index) {
  CHECK(GetDevice() == index->GetDevice())
      << "index must be on the same device as input.";
  return std::make_shared<autograd::Gather>(dim)->Apply(
      {shared_from_this(), index})[0];
}

std::shared_ptr<Tensor> Tensor::RepeatInterleave(int64_t repeat, int64_t dim) {
  if (dim < 0) {
    dim += static_cast<int64_t>(Dims().size());
  }
  return std::make_shared<autograd::RepeatInterleave>(repeat, dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  if (FeedbackManager::Instance().ShouldForceLegacy("View")) {
    auto inferred =
        TensorImpl::InferViewShape(static_cast<int64_t>(NumElements()), dims);
    auto input_contig = FeedbackManager::Instance().EnsureContiguous(
        shared_from_this(), "View", "input",
        FallbackReason::kForcedLegacyFallback, "Forced legacy NoOp View");
    return std::make_shared<autograd::NoOp>(inferred)->Apply(
        {input_contig})[0];
  }
  return std::make_shared<autograd::View>(dims)->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Reshape>(dims)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Expand>(dims)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::AsStrided(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    std::optional<int64_t> storage_offset) {
  const int64_t offset = storage_offset.value_or(StorageOffset());
  return std::make_shared<Tensor>(Storage(), offset, dims, strides, Dtype(),
                                  false);
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) {
    return shared_from_this();
  }
  return std::make_shared<autograd::Contiguous>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> TryMaterializeContiguousOnDevice(const Tensor &src) {
  const Device dev = src.GetDevice();
  if (dev.type() != Device::DeviceType::kPrivateUse1 || src.IsContiguous() ||
      src.NumElements() == 0 || src.StorageOffset() < 0) {
    return nullptr;
  }
  if (!Dispatcher::Instance().HasKernel(
          {Device::DeviceType::kPrivateUse1, "TransposeForward"}) ||
      !Dispatcher::Instance().HasKernel(
          {Device::DeviceType::kPrivateUse1, "SliceForward"})) {
    return nullptr;
  }

  const auto &dims = src.Dims();
  const auto &strides = src.Strides();
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  eff_dims.reserve(dims.size());
  eff_strides.reserve(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] <= 1) {
      continue;
    }
    if (strides[i] <= 0) {
      return nullptr;
    }
    if (!eff_dims.empty() && eff_strides.back() == dims[i] * strides[i]) {
      eff_dims.back() *= dims[i];
      eff_strides.back() = strides[i];
    } else {
      eff_dims.push_back(dims[i]);
      eff_strides.push_back(strides[i]);
    }
  }

  if (eff_dims.empty()) {
    auto out = std::make_shared<Tensor>(dims, src.Dtype(), dev);
    core::DeviceGuard guard(dev);
    auto *impl = core::GetDeviceGuardImpl(dev.type());
    impl->MemcpyAsync(out->DataPtr(), src.DataPtr(), out->SizeInBytes(),
                      core::MemcpyKind::kD2D, impl->GetStream(dev));
    return out;
  }

  const size_t k = eff_dims.size();
  std::vector<size_t> order(k);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return eff_strides[a] > eff_strides[b];
  });

  std::vector<int64_t> sorted_dims(k);
  std::vector<int64_t> sorted_strides(k);
  for (size_t j = 0; j < k; ++j) {
    sorted_dims[j] = eff_dims[order[j]];
    sorted_strides[j] = eff_strides[order[j]];
    if (j > 0 && sorted_strides[j - 1] <= sorted_strides[j]) {
      return nullptr;
    }
  }

  bool is_pure_permute = (sorted_strides.back() == 1);
  if (is_pure_permute) {
    for (size_t j = k - 1; j > 0; --j) {
      if (sorted_strides[j - 1] != sorted_dims[j] * sorted_strides[j]) {
        is_pure_permute = false;
        break;
      }
    }
  }

  std::shared_ptr<Tensor> cur;
  if (is_pure_permute) {
    cur = std::make_shared<Tensor>(src.Storage(), src.StorageOffset(),
                                   sorted_dims, sorted_strides, src.Dtype());
  } else {
    std::vector<int64_t> parent_strides(k, 1);
    std::vector<int64_t> parent_dims(k, 1);
    std::vector<int64_t> starts(k, 0);
    std::vector<int64_t> ends(k, 0);
    std::vector<int64_t> steps(k, 1);
    steps[k - 1] = sorted_strides[k - 1];
    for (int64_t j = static_cast<int64_t>(k) - 2; j >= 0; --j) {
      if (sorted_strides[j] % parent_strides[j + 1] != 0) {
        return nullptr;
      }
      parent_strides[j] = sorted_strides[j];
      parent_dims[j + 1] = sorted_strides[j] / parent_strides[j + 1];
      steps[j] = 1;
    }

    int64_t rem = src.StorageOffset();
    for (size_t j = 0; j < k; ++j) {
      starts[j] = rem / parent_strides[j];
      rem %= parent_strides[j];
    }
    if (rem != 0) {
      return nullptr;
    }

    for (size_t j = 1; j < k; ++j) {
      ends[j] = starts[j] + (sorted_dims[j] - 1) * steps[j] + 1;
      if (ends[j] > parent_dims[j]) {
        return nullptr;
      }
    }
    ends[0] = starts[0] + (sorted_dims[0] - 1) * steps[0] + 1;
    parent_dims[0] = ends[0];

    const size_t elem_size = kDataTypeToSize.at(src.Dtype());
    const size_t storage_numel = src.Storage()->Nbytes() / elem_size;
    int64_t parent_numel = 1;
    for (int64_t d : parent_dims) {
      parent_numel *= d;
    }
    if (parent_numel <= 0 ||
        static_cast<size_t>(parent_numel) > storage_numel) {
      return nullptr;
    }

    auto parent_alias = std::make_shared<Tensor>(
        src.Storage(), 0, parent_dims, parent_strides, src.Dtype());
    cur = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kPrivateUse1, "SliceForward"}, parent_alias,
        starts, ends, steps);
  }

  std::vector<size_t> cur_pos = order;
  for (size_t a = 0; a < k; ++a) {
    if (cur_pos[a] == a) {
      continue;
    }
    size_t b = a + 1;
    while (b < k && cur_pos[b] != a) {
      ++b;
    }
    cur = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kPrivateUse1, "TransposeForward"}, cur,
        static_cast<int64_t>(a), static_cast<int64_t>(b));
    std::swap(cur_pos[a], cur_pos[b]);
  }

  if (cur->Storage() == src.Storage()) {
    auto out = std::make_shared<Tensor>(dims, src.Dtype(), dev);
    core::DeviceGuard guard(dev);
    auto *impl = core::GetDeviceGuardImpl(dev.type());
    impl->MemcpyAsync(out->DataPtr(), cur->DataPtr(), out->SizeInBytes(),
                      core::MemcpyKind::kD2D, impl->GetStream(dev));
    return out;
  }

  if (cur->Dims() != dims) {
    return std::make_shared<Tensor>(
        cur->Storage(), cur->StorageOffset(), dims,
        TensorImpl::ComputeContiguousStrides(dims), src.Dtype());
  }
  return cur;
}

bool Tensor::IsContiguous() const { return impl_->IsContiguous(); }

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  const auto &dims = Dims();
  auto ndim = dims.size();
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim < ndim);

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < static_cast<int64_t>(ndim); ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(dims[i]);
    } else {
      flatten_size *= dims[i];
      if (i == end_dim) {
        new_shape.push_back(flatten_size);
      }
    }
  }

  return Reshape(new_shape);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  std::vector<int64_t> new_shape = Dims();
  if (dim < 0) {
    dim += new_shape.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, new_shape.size());
  CHECK_EQ(new_shape[dim], 1)
      << "Cannot squeeze dim " << dim << " because size (" << new_shape[dim]
      << ") != 1.";

  new_shape.erase(new_shape.begin() + dim);

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  const auto &dims = Dims();
  if (dim < 0) {
    dim += dims.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, dims.size());

  std::vector<int64_t> new_shape = dims;
  new_shape.insert(new_shape.begin() + dim, 1);

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  return std::make_shared<autograd::Slice>(starts, ends, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  const auto &dims = Dims();
  // Slice only on one dimension
  if (dim < 0) {
    dim += dims.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, dims.size());
  std::vector<int64_t> starts(dims.size(), 0);
  std::vector<int64_t> ends = dims;
  std::vector<int64_t> steps(dims.size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const auto &dims = Dims();
  const int64_t ndim = static_cast<int64_t>(dims.size());
  if (dim < 0) {
    dim += ndim;
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, ndim);
  if (start < 0) {
    start += dims[dim];
  }
  CHECK_GE(start, 0);
  CHECK_GE(length, 0);
  CHECK_LE(start + length, dims[dim]);
  return Slice(dim, start, start + length, 1);
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Permute>(dims)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::MaskedFill(const std::shared_ptr<Tensor> &mask,
                                           float value) {
  return std::make_shared<autograd::Mask>(mask, value)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Matmul(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Matmul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Outer(const std::shared_ptr<Tensor> &other) {
  // TODO(zbl): Use Reshape + MatMul
  return std::make_shared<autograd::Outer>()->Apply(
      {shared_from_this(), other})[0];
}

// distribution
std::shared_ptr<Tensor> Tensor::Uniform(float from, float to,
                                        std::optional<std::mt19937> generator) {
  return nn::init::Uniform(shared_from_this(), from, to, generator);
}

// autograd related
std::shared_ptr<Tensor> Tensor::RequiresGrad() {
  requires_grad_ = true;
  return shared_from_this();
}

std::shared_ptr<Tensor> Tensor::grad() const {
  if (grad_ && grad_is_zero_) {
    grad_->Fill(0.0);
    grad_is_zero_ = false;
  }
  return grad_;
}

std::shared_ptr<Tensor> Tensor::raw_grad() const { return grad_; }

void Tensor::set_grad(const std::shared_ptr<Tensor> &grad) {
  if (grad) {
    CHECK(grad->GetDevice() == GetDevice());
    CHECK(grad->Dtype() == Dtype());
    CHECK(grad->Dims() == Dims());
    grad_ = grad;
  } else {
    grad_.reset();
  }
  grad_is_zero_ = false;
}

bool Tensor::IsGradZero() const { return grad_is_zero_; }

void Tensor::ClearGradZero() { grad_is_zero_ = false; }

bool Tensor::requires_grad() const { return requires_grad_; }
void Tensor::set_requires_grad(bool requires_grad) {
  requires_grad_ = requires_grad;
}

bool Tensor::is_expert_parallel() const { return is_expert_parallel_; }
void Tensor::set_is_expert_parallel(bool is_expert_parallel) {
  is_expert_parallel_ = is_expert_parallel;
}

bool Tensor::is_leaf() const { return is_leaf_; }
void Tensor::set_is_leaf(bool is_leaf) { is_leaf_ = is_leaf; }

std::shared_ptr<autograd::Function> Tensor::grad_fn() const { return grad_fn_; }
void Tensor::set_grad_fn(std::shared_ptr<autograd::Function> grad_fn) {
  grad_fn_ = grad_fn;
}

int Tensor::output_idx() const { return output_idx_; }
void Tensor::set_output_idx(int output_idx) { output_idx_ = output_idx; }

void Tensor::ZeroGrad(bool set_to_none) {
  if (grad_) {
    if (set_to_none) {
      grad_.reset();
      grad_is_zero_ = false;
    } else {
      // Lazy zero-grad: defer Fill(0.0) until external grad() inspection; if
      // AccumulateGrad arrives first, it overwrites or steals the buffer with
      // zero Fill and zero AccumulateGradKernel launches.
      grad_is_zero_ = true;
    }
  } else {
    grad_is_zero_ = false;
  }
}

void Tensor::MarkGradOverwriteOnNextAccum() { grad_overwrite_once_ = true; }

bool Tensor::ConsumeGradOverwriteFlag() {
  bool flag = grad_overwrite_once_;
  grad_overwrite_once_ = false;
  return flag;
}

void Tensor::Backward(std::shared_ptr<Tensor> gradient, bool retain_graph,
                      bool create_graph) const {
  CHECK(!retain_graph && !create_graph) << "Not implemented yet!";
  if (grad_fn_) {
    const auto &dims = Dims();
    const DataType dtype = Dtype();
    if (!gradient) {
      CHECK_EQ(dims.size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims.size(), gradient->Dims().size());
      for (size_t idx = 0; idx < dims.size(); ++idx) {
        CHECK_EQ(dims[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->BackwardPartial(gradient, output_idx_);
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment

  if (grad_accumulator_ == nullptr) {
    grad_accumulator_ =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  }

  return grad_accumulator_;
}

void Tensor::ResetAccumulator() {
  if (grad_accumulator_) {
    grad_accumulator_.reset();
  }
}

void Tensor::RegisterPreAccumulateGradHook(
    std::shared_ptr<autograd::PreAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "pre accumulate grad hooks cannot be registered on non-leaf tensors";

  pre_accumulate_grad_hook_ = hook;
}

autograd::PreAccumulateGradHook *Tensor::pre_accumulate_grad_hook() const {
  return pre_accumulate_grad_hook_.get();
}

void Tensor::RegisterPostAccumulateGradHook(
    std::shared_ptr<autograd::PostAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "post accumulate grad hooks cannot be registered on non-leaf tensors";

  post_accumulate_grad_hook_ = hook;
}

autograd::PostAccumulateGradHook *Tensor::post_accumulate_grad_hook() const {
  return post_accumulate_grad_hook_.get();
}

const std::shared_ptr<autograd::GradDestinationHint> &Tensor::grad_dest_hint()
    const {
  return grad_dest_hint_;
}

void Tensor::set_grad_dest_hint(
    std::shared_ptr<autograd::GradDestinationHint> hint) {
  grad_dest_hint_ = std::move(hint);
}

std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
  os << "Tensor(data_ptr=" << static_cast<const void *>(tensor.DataPtr())
     << ", dims=[";
  for (const auto &dim : tensor.Dims()) {
    os << dim << ", ";
  }
  os << "], dtype=" << kDataTypeToDesc.at(tensor.Dtype())
     << ", requires_grad=" << tensor.requires_grad() << ")";
  return os;
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Equals(b);
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t,
                                   float scalar) {
  return t->Equals(scalar);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Lt(b);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Gt(b);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Le(b);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator<=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Ge(b);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator&(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->And(b);
}

std::shared_ptr<Tensor> operator|(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Or(b);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Add(t2);
}

std::shared_ptr<Tensor> operator+(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Sub(t2);
}

std::shared_ptr<Tensor> operator-(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Neg()->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(-scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t) {
  return t->Neg();
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Mul(t2);
}

std::shared_ptr<Tensor> operator*(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Div(t2);
}

std::shared_ptr<Tensor> operator/(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Reciprocal()->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(1.0f / scalar);
}

void Tensor::SaveAsNpy(const std::string &path) const {
  const auto &dims = Dims();
  const DataType dtype = Dtype();
  // TODO(zbl): support other dtypes
  CHECK(dtype == DataType::kFLOAT32);

  const size_t num_elements = NumElements();
  const size_t num_bytes = num_elements * sizeof(float);

  // Prepare host buffer
  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims, dtype, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  // Write .npy file
  std::ofstream file(path, std::ios::binary);
  CHECK(file.is_open()) << "Failed to open file for writing: " << path;

  // Write magic string
  file.write("\x93NUMPY", 6);

  // Write version
  uint8_t major = 1;
  uint8_t minor = 0;
  file.put(major);
  file.put(minor);

  // Construct header
  std::ostringstream header_ss;
  header_ss << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < dims.size(); ++i) {
    header_ss << dims[i];
    if (i != dims.size() - 1) {
      header_ss << ", ";
    }
  }
  if (dims.size() == 1) {
    header_ss << ",";
  }
  header_ss << ") }";

  std::string header = header_ss.str();

  // Pad header to 16-byte alignment
  size_t header_len = header.size() + 1;  // +1 for newline
  size_t padding = 16 - ((10 + header_len) % 16);
  header.append(padding, ' ');
  header += '\n';

  uint16_t header_size = static_cast<uint16_t>(header.size());
  file.write(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
  file.write(header.c_str(), header.size());

  // Write data
  file.write(reinterpret_cast<const char *>(cpu_tensor.DataPtr()), num_bytes);

  file.close();
}

void Tensor::SetPrintOptions(std::optional<int64_t> precision,
                             std::optional<int64_t> threshold,
                             std::optional<int64_t> edge_items,
                             std::optional<int64_t> linewidth,
                             std::optional<std::string> profile,
                             std::optional<bool> sci_mode) {
  PrintOptions &opts = PrintOptions::Get();
  if (profile) {
    // ref: https://github.com/pytorch/pytorch/blob/main/torch/_tensor_str.py
    std::string &profile_name = *profile;
    std::transform(profile_name.begin(), profile_name.end(),
                   profile_name.begin(), ::tolower);
    if (profile_name == "default") {
      opts.precision = 4;
      opts.threshold = 1000;
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "short") {
      opts.precision = 4;
      opts.threshold = 100;
      opts.edge_items = 2;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "full") {
      opts.precision = 4;
      opts.threshold = std::numeric_limits<int64_t>::max();
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else {
      LOG(WARNING) << "Undefined profile name: " << profile_name;
    }
  }

  if (precision) {
    opts.precision = *precision;
  }
  if (threshold) {
    opts.threshold = *threshold;
  }
  if (edge_items) {
    opts.edge_items = *edge_items;
  }
  if (linewidth) {
    opts.linewidth = *linewidth;
  }
  if (sci_mode) {
    opts.sci_mode = *sci_mode;
  }
}

void Tensor::Print(std::ostream &os) const {
  /*
      Print tensor in torch.tensor/np.array style.
  */
  const auto &dims = Dims();
  const DataType dtype = Dtype();
  // TODO(zbl): support other dtypes
  CHECK(dtype == DataType::kFLOAT32);

  const size_t num_elements = NumElements();

  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims, dtype, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  const float *buffer = static_cast<float *>(cpu_tensor.DataPtr());

  const PrintOptions &opts = PrintOptions::Get();
  const int64_t precision = opts.precision;
  const int64_t threshold = opts.threshold;
  const int64_t edge_items = opts.edge_items;
  const int64_t linewidth = opts.linewidth;
  const int64_t base_indent = 8;  // length of "tensor(["

  bool use_sci = opts.sci_mode.value_or(false);
  if (!opts.sci_mode.has_value()) {
    for (int idx = 0; idx < NumElements(); ++idx) {
      const auto v = buffer[idx];
      float abs_v = std::fabs(v);
      if ((abs_v > 0.0f && abs_v < 1e-4f) || abs_v >= 1e+4f) {
        use_sci = true;
        break;
      }
    }
  }

  auto format_float = [&](float val) -> std::string {
    std::ostringstream ss;
    if (use_sci) {
      ss << std::scientific << std::setprecision(precision);
    } else {
      ss << std::fixed << std::setprecision(precision);
    }
    ss << val;
    return ss.str();
  };

  std::vector<std::string> str_vals(num_elements);
  size_t max_width = 0;
  for (size_t i = 0; i < num_elements; ++i) {
    str_vals[i] = format_float(buffer[i]);
    max_width = std::max(max_width, str_vals[i].length());
  }

  const int ndim = dims.size();

  if (ndim == 0) {
    os << "Tensor(";
    if (num_elements == 0) {
      os << "[], ";
    } else {
      os << str_vals[0] << ", ";
    }
    os << "dtype=float32, shape=())\n";
    return;
  }

  std::function<void(int, size_t, int)> print_rec;
  print_rec = [&](int dim, size_t offset, int indent) {
    os << "[";
    size_t step = 1;
    for (int d = dim + 1; d < ndim; ++d) {
      step *= dims[d];
    }
    int n = dims[dim];

    if (dim == ndim - 1) {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      } else {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
        os << ", ...";
        line_len += 5;  // length of ", ..."
        if (linewidth > 0 && line_len + max_width > linewidth) {
          os << "\n" << std::string(base_indent + indent + 1, ' ');
          line_len = base_indent + indent + 1;
        } else {
          os << ", ";
          line_len += 2;
        }
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      }
    } else {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      } else {
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
        os << ",\n"
           << std::string(base_indent + indent, ' ') << "...\n"
           << std::string(base_indent + indent, ' ');
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      }
    }
    os << "]";
  };

  os << "Tensor(";
  if (num_elements == 0) {
    os << "[], ";
  } else {
    print_rec(0, 0, 0);
    os << ", \n";
  }

  os << std::string(base_indent - 1, ' ') << "dtype=float32, shape=(";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << dims[i];
  }
  if (dims.size() == 1) {
    os << ",";
  }
  os << "))\n";
}
}  // namespace infini_train
