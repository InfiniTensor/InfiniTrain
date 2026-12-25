#include <stdint.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/strided_kernel.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::layout {
namespace {
size_t IndexOffset(size_t linear, const Shape &sizes, const Shape &strides) {
  size_t offset = 0;
  for (size_t i = sizes.size(); i-- > 0;) {
    offset += (linear % sizes[i]) * strides[i];
    linear /= sizes[i];
  }
  return offset;
}

// Find the longest physically contiguous suffix shared by the source and
// destination. Logical singleton axes never constrain a stride.
size_t ContiguousBlock(const Tensor &src, const Tensor &dst) {
  if (src.IsContiguous() && dst.IsContiguous()) return src.NumElements();
  size_t block = 1;
  for (size_t i = src.Dims().size(); i-- > 0;) {
    if (src.Dims()[i] == 1) continue;
    if (src.Strides()[i] != static_cast<int64_t>(block) ||
        dst.Strides()[i] != static_cast<int64_t>(block))
      break;
    block *= src.Dims()[i];
  }
  return block;
}

void CopyAcrossDevices(Tensor &dst, const Tensor &src) {
  // A host allocation bridges two different device streams. Complete each
  // transfer before the next device reads it or the host allocation expires.
  Tensor host(src.Dims(), src.Dtype(), Device());
  host.CopyFrom(src);
  const auto from = src.GetDevice();
  core::GetDeviceGuardImpl(from.type())->SynchronizeDevice(from);
  dst.CopyFrom(host);
  const auto to = dst.GetDevice();
  core::GetDeviceGuardImpl(to.type())->SynchronizeDevice(to);
}

bool TryDeviceCopy(Tensor &dst, const Tensor &src, size_t width) {
  const auto device = src.GetDevice();
  if (src.Dims().size() > kDeviceLayoutRank ||
      !Dispatcher::Instance().HasKernel({device.type(), "CopyStrided"}))
    return false;
  IndexMap map{};
  map.rank = static_cast<int>(src.Dims().size());
  map.count = src.NumElements();
  std::copy(src.Dims().begin(), src.Dims().end(), map.size);
  std::copy(src.Strides().begin(), src.Strides().end(), map.left);
  std::copy(dst.Strides().begin(), dst.Strides().end(), map.right);
  Dispatcher::Instance().Call<void>({device.type(), "CopyStrided"}, device, map,
                                    width, src.DataPtr(), dst.DataPtr());
  return true;
}
}  // namespace

void CheckWritable(const Tensor &destination) {
  if (destination.IsContiguous()) return;
  for (size_t i = 0; i < destination.Dims().size(); ++i) {
    if (destination.Dims()[i] > 1 && destination.Strides()[i] == 0) {
      throw std::invalid_argument(
          "copy into a broadcast destination is ambiguous");
    }
  }
}

void Copy(Tensor &dst, const Tensor &src) {
  if (!src.NumElements()) return;
  if (dst.SharesStorage(src)) {
    if (dst.StorageOffset() == src.StorageOffset() &&
        (dst.Strides() == src.Strides() ||
         (dst.IsContiguous() && src.IsContiguous())))
      return;
    // Copying between overlapping views must see the original source.
    Copy(dst, *src.DenseCopy());
    return;
  }
  CheckWritable(dst);
  const auto from = src.GetDevice(), to = dst.GetDevice();
  const bool src_cpu = from.type() == Device::DeviceType::kCPU;
  const bool dst_cpu = to.type() == Device::DeviceType::kCPU;
  if (!src_cpu && !dst_cpu && from != to) return CopyAcrossDevices(dst, src);

  const auto device = dst_cpu ? from : to;
  core::DeviceGuard guard(device);
  const size_t width = kDataTypeToSize.at(src.Dtype());
  const size_t block = ContiguousBlock(src, dst);
  const bool dense = block == src.NumElements();
  if (!dense && !src_cpu && from == to && TryDeviceCopy(dst, src, width))
    return;

  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  const auto kind = src_cpu == dst_cpu ? core::MemcpyKind::kD2D
                                       : (src_cpu ? core::MemcpyKind::kH2D
                                                  : core::MemcpyKind::kD2H);
  auto *out = static_cast<char *>(dst.DataPtr());
  const auto *in = static_cast<const char *>(src.DataPtr());
  if (dense) {
    impl->MemcpyAsync(out, in, src.SizeInBytes(), kind, stream);
    return;
  }
  for (size_t i = 0; i < src.NumElements(); i += block) {
    auto *target = out + IndexOffset(i, dst.Dims(), dst.Strides()) * width;
    const auto *source = in + IndexOffset(i, src.Dims(), src.Strides()) * width;
    if (src_cpu && dst_cpu)
      std::memcpy(target, source, block * width);
    else
      impl->MemcpyAsync(target, source, block * width, kind, stream);
  }
}

void Fill(Tensor &dst, Scalar value) {
  Report("Fill", dst, "fill temporary and scatter unique elements");
  auto dims = dst.Dims();
  for (size_t i = 0; i < dims.size(); ++i)
    if (dims[i] && dst.Strides()[i] == 0) dims[i] = 1;
  auto unique = dst.Alias(dims, dst.Strides());
  auto dense = std::make_shared<Tensor>(dims, dst.Dtype(), dst.GetDevice());
  if (!dense->NumElements()) return;
  dense->Fill(value);
  Copy(*unique, *dense);
}
}  // namespace infini_train::layout

namespace infini_train {
void Tensor::CopyFrom(const Tensor &src) {
  CHECK(Dtype() == src.Dtype())
      << "Tensor::CopyFrom dtype mismatch: dst=" << static_cast<int>(Dtype())
      << " src=" << static_cast<int>(src.Dtype());
  CHECK_EQ(NumElements(), src.NumElements())
      << "Tensor::CopyFrom element count mismatch";
  CHECK(Dims() == src.Dims()) << "Tensor::CopyFrom shape mismatch";
  layout::Copy(*this, src);
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

std::shared_ptr<Tensor> Tensor::DenseCopy() const {
  auto out = std::make_shared<Tensor>(dims_, dtype_, GetDevice());
  layout::Copy(*out, *this);
  out->sequence_parallel_ = sequence_parallel_;
  out->is_expert_parallel_ = is_expert_parallel_;
  return out;
}
}  // namespace infini_train
