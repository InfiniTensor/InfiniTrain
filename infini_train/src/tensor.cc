#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string_view>
#include <unordered_map>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/broadcast.h"
#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/utils/string_utils.h"

namespace infini_train {
PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

namespace {
struct BlockSlot {
  size_t capacity;
  void *data = nullptr;
  bool idle = false;
  const TensorBuffer *owner = nullptr;
};
struct ReuseState {
  Device device;
  const void *stream;
  BlockSlot slots[2];
};
thread_local std::optional<ReuseState> reuse;
}  // namespace

BufferReuseGuard::BufferReuseGuard(bool enable, Device device, size_t large,
                                   size_t small)
    : active_(enable && device.IsCUDA() && large >= small && small > 0) {
  if (!active_) return;
  CHECK(!reuse);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  reuse.emplace(
      ReuseState{device, impl->GetStream(device), {{small}, {large}}});
}

BufferReuseGuard::~BufferReuseGuard() {
  if (!active_) return;
  core::DeviceGuard guard(reuse->device);
  auto *impl = core::GetDeviceGuardImpl(reuse->device.type());
  auto *stream = impl->GetStream(reuse->device);
  CHECK(stream == reuse->stream);
  for (auto &slot : reuse->slots)
    if (slot.idle) impl->FreeAsync(slot.data, stream);
  reuse.reset();
}

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  VLOG(3) << "Storage alloc device=" << device.ToString() << " bytes=" << size;
  if (size == 0) return;
  auto *stream = impl->GetStream(device);
  if (reuse && reuse->device == device && reuse->stream == stream &&
      (size == reuse->slots[0].capacity || size == reuse->slots[1].capacity)) {
    for (auto &slot : reuse->slots) {
      if (slot.capacity < size || (!slot.idle && slot.data)) continue;
      if (!slot.data) impl->MallocAsync(&slot.data, slot.capacity, stream);
      slot.owner = this;
      data_ = slot.data;
      slot.idle = false;
      return;
    }
  }
  impl->MallocAsync(&data_, size, stream);
}

TensorBuffer::~TensorBuffer() {
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  if (!data_) return;
  auto *stream = impl->GetStream(device_);
  if (reuse && reuse->device == device_) {
    for (auto &slot : reuse->slots)
      if (data_ == slot.data && this == slot.owner) {
        slot.owner = nullptr;
        if (reuse->stream == stream) {
          slot.idle = true;
          return;
        }
        slot.data = nullptr;
      }
  }
  impl->FreeAsync(data_, stream);
}

void *TensorBuffer::DataPtr() { return data_; }

const void *TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

namespace {
size_t CheckedNumel(const std::vector<int64_t> &dims) {
  size_t count = 1;
  for (auto size : dims) {
    CHECK_GE(size, 0);
    CHECK(size == 0 ||
          count <=
              static_cast<size_t>(std::numeric_limits<int64_t>::max() / size));
    count *= size;
  }
  return count;
}

bool HasProvenLayout(const Tensor &tensor, bool dense) {
  if (tensor.IsContiguous() || tensor.NumElements() < 2) return true;
  const auto &shape = tensor.Dims();
  const auto &strides = tensor.Strides();
  std::vector<size_t> axes;
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] > 1) axes.push_back(i);
  std::sort(axes.begin(), axes.end(),
            [&](size_t a, size_t b) { return strides[a] < strides[b]; });
  size_t span = 1;
  for (auto axis : axes) {
    const auto stride = static_cast<size_t>(strides[axis]);
    if (stride < span || (dense && stride != span)) return false;
    span += static_cast<size_t>(shape[axis] - 1) * strides[axis];
  }
  return true;
}

}  // namespace

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims),
      strides_(ComputeStrides(dims)),
      dtype_(dtype),
      requires_grad_(requires_grad) {
  num_elements_ = CheckedNumel(dims);
  CHECK_LE(num_elements_,
           std::numeric_limits<size_t>::max() / kDataTypeToSize.at(dtype_));
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : Tensor(tensor, offset, dims,
             offset == 0 && dims == tensor.dims_ ? tensor.strides_
                                                 : ComputeStrides(dims)) {
  CHECK(tensor.IsContiguous() || (offset == 0 && dims == tensor.dims_))
      << "Raw byte-range aliases require contiguous storage";
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides)
    : buffer_(tensor.buffer_),
      mutation_counter_(tensor.mutation_counter_),
      offset_(tensor.offset_ + offset),
      dims_(dims),
      strides_(strides),
      num_elements_(CheckedNumel(dims)),
      dtype_(tensor.dtype_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  const size_t width = kDataTypeToSize.at(dtype_);
  CHECK_LE(offset, std::numeric_limits<size_t>::max() - tensor.offset_);
  // Empty views carry their logical offset without addressing an element.
  if (num_elements_ != 0) CHECK_LT(offset_, buffer_->Size());
  CHECK_EQ(offset_ % width, 0);
  CHECK_EQ(dims_.size(), strides_.size());
  size_t available =
      num_elements_ == 0 ? 0 : (buffer_->Size() - offset_) / width;
  size_t contiguous_stride = 1;
  for (size_t i = dims_.size(); i-- > 0;) {
    CHECK_GE(dims_[i], 0);
    CHECK_GE(strides_[i], 0);
    if (num_elements_ == 0 || dims_[i] <= 1) continue;
    const size_t extent = dims_[i] - 1;
    CHECK_GT(available, 0);
    CHECK_LE(static_cast<size_t>(strides_[i]), (available - 1) / extent);
    available -= extent * strides_[i];
    is_contiguous_ &= static_cast<size_t>(strides_[i]) == contiguous_stride;
    contiguous_stride *= dims_[i];
  }
  CHECK(num_elements_ == 0 || available > 0);
  sequence_parallel_ = tensor.sequence_parallel_;
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : dims_(dims),
      strides_(ComputeStrides(dims)),
      dtype_(dtype),
      num_elements_(CheckedNumel(dims)) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  CHECK_LE(num_elements_,
           std::numeric_limits<size_t>::max() / kDataTypeToSize.at(dtype_));
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);

  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  if (!num_elements_) return;
  impl->MemcpyAsync(buffer_->DataPtr(), data, buffer_->Size(),
                    device.type() == Device::DeviceType::kCPU
                        ? core::MemcpyKind::kD2D
                        : core::MemcpyKind::kH2D,
                    impl->GetStream(device));
}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data) {
  CHECK(tensor.IsContiguous());
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  CHECK_LE(tensor.offset_, tensor.buffer_->Size());
  const auto capacity = tensor.buffer_->Size() - tensor.offset_;
  CHECK_EQ(offset % kDataTypeToSize.at(dtype_), 0);
  CHECK_LE(offset, capacity);
  CHECK_LE(SizeInBytes(), capacity - offset);

  if (preserve_data) {
    // Create a view of original tensor buffer
    auto new_tensor = Tensor(tensor, offset, Dims());
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  MarkModified();
  strides_ = ComputeStrides(dims_);
  is_contiguous_ = true;
  buffer_ = tensor.buffer_;
  mutation_counter_ = tensor.mutation_counter_;
  offset_ = tensor.offset_ + offset;
}

Device Tensor::GetDevice() const { return buffer_->GetDevice(); }

void *Tensor::DataPtr() {
  if (num_elements_ == 0) return nullptr;
  return offset_ ? reinterpret_cast<uint8_t *>(buffer_->DataPtr()) + offset_
                 : buffer_->DataPtr();
}

const void *Tensor::DataPtr() const {
  if (num_elements_ == 0) return nullptr;
  return offset_
             ? reinterpret_cast<const uint8_t *>(buffer_->DataPtr()) + offset_
             : buffer_->DataPtr();
}

size_t Tensor::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }

size_t Tensor::NumElements() const { return num_elements_; }

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

size_t Tensor::StorageOffset() const {
  return offset_ / kDataTypeToSize.at(dtype_);
}

const std::shared_ptr<std::atomic<uint64_t>> &Tensor::MutationCounter() const {
  return mutation_counter_;
}

void Tensor::MarkModified() {
  mutation_counter_->fetch_add(1, std::memory_order_relaxed);
}

bool Tensor::IsNonOverlapping() const { return HasProvenLayout(*this, false); }
bool Tensor::IsNonOverlappingAndDense() const {
  return HasProvenLayout(*this, true);
}
bool Tensor::SharesStorageWith(const Tensor &other) const {
  return buffer_ == other.buffer_;
}

bool Tensor::OwnsStorage() const { return buffer_.use_count() == 1; }

DataType Tensor::Dtype() const { return dtype_; }

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(*this, 0, dims_);
}

void Tensor::Fill(Scalar value) {
  if (NumElements() == 0) return;
  if (!IsContiguous()) {
    auto unique_shape = dims_;
    for (size_t i = 0; i < dims_.size(); ++i)
      if (strides_[i] == 0) unique_shape[i] = 1;
    if (unique_shape != dims_) {
      std::make_shared<Tensor>(*this, 0, unique_shape, strides_)->Fill(value);
      return;
    }
  }
  CHECK(IsNonOverlapping()) << "Cannot write into an overlapping view";
  MarkModified();
  if (!IsContiguous() && !GetDevice().IsCPU()) {
    if (GetDevice().IsCUDA()) {
      core::DeviceGuard guard(GetDevice());
      if (Dispatcher::Instance().Call<bool>({GetDevice().type(), "FillStrided"},
                                            shared_from_this(), value))
        return;
    }
    auto dense = std::make_shared<Tensor>(dims_, dtype_, GetDevice());
    dense->Fill(value);
    CopyFrom(*dense);
    return;
  }
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous());
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous());
  CHECK_EQ(dims_.size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

namespace {
class TensorConversion : public autograd::Function {
 public:
  TensorConversion(DataType dtype, Device device)
      : Function("ToCopyFunction"), dtype_(dtype), device_(device) {}

  bool SupportsStridedInput(const Tensor &) const override { return true; }
  bool SupportsStridedGradOutput(const Tensor &) const override { return true; }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    const auto &source = inputs.at(0);
    source_dtype_ = source->Dtype();
    source_device_ = source->GetDevice();
    auto output = std::make_shared<Tensor>(
        source_device_ == device_
            ? source->ToData(dtype_, dtype_ == source_dtype_)
            : source->ToData(device_));
    if (source_dtype_ != dtype_ || source_device_ != device_)
      output->set_grad(nullptr);
    return {output};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    const auto &grad = grads.at(0);
    if (source_device_ != device_)
      return {std::make_shared<Tensor>(grad->ToData(source_device_))};
    return {std::make_shared<Tensor>(grad->ToData(source_dtype_))};
  }

 private:
  DataType dtype_, source_dtype_;
  Device device_, source_device_;
};
}  // namespace

Tensor Tensor::To(Device device) {
  if (device == GetDevice() && !is_leaf_) return *this;
  if (requires_grad_ && IsFloatingPointDType(dtype_) &&
      (autograd::GradMode::IsEnabled() ||
       autograd::GradMode::PropagateRequiresGrad())) {
    auto self = weak_from_this().lock();
    if (!self && !is_leaf_) self = std::make_shared<Tensor>(*this);
    CHECK(self) << "Differentiable leaf tensors require shared ownership";
    return *std::make_shared<TensorConversion>(dtype_, device)
                ->Apply({self})[0];
  }
  auto output = ToData(device, device == GetDevice());
  if (GetDevice() != device) {
    output.set_requires_grad(false);
    output.set_grad(nullptr);
  }
  return output;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == dtype_ && !is_leaf_) return *this;
  if (requires_grad_ && IsFloatingPointDType(dtype_) &&
      IsFloatingPointDType(dtype) &&
      (autograd::GradMode::IsEnabled() ||
       autograd::GradMode::PropagateRequiresGrad())) {
    auto self = weak_from_this().lock();
    if (!self && !is_leaf_) self = std::make_shared<Tensor>(*this);
    CHECK(self) << "Differentiable leaf tensors require shared ownership";
    return *std::make_shared<TensorConversion>(dtype, GetDevice())
                ->Apply({self})[0];
  }
  auto output = ToData(dtype, dtype == dtype_);
  if (dtype != dtype_) {
    output.set_requires_grad(false);
    output.set_grad(nullptr);
  }
  return output;
}

Tensor Tensor::ToData(Device device, bool copy_grad) {
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (copy_grad && grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  Tensor new_tensor(dims_, dtype_, device);
  new_tensor.CopyFrom(*this);

  if (copy_grad && grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->ToData(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::ToData(DataType dtype, bool copy_grad) {
  if (dtype == dtype_) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (copy_grad && grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  auto self = weak_from_this().lock();
  if (!self) self = Detach();
  std::shared_ptr<Tensor> converted;
  if (!IsContiguous() && device.IsCUDA()) {
    converted = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "CastStrided"}, self, dtype);
  }
  if (!converted) {
    autograd::NoGradGuard no_grad;
    auto source = IsContiguous() || device.IsCPU() ? self : self->Contiguous();
    converted = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Cast"}, source, dtype);
  }
  auto new_tensor = *converted;

  if (copy_grad && grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->ToData(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

namespace {
// Every address lies in a (possibly repeated) contiguous run whose start
// differs from the storage offset by a multiple of period, in elements.
struct CopyPattern {
  size_t run = 1;
  size_t period = 0;
};

CopyPattern AnalyzeCopy(const Tensor &t) {
  CopyPattern result;
  bool suffix = true;
  for (size_t i = t.Dims().size(); i-- > 0;) {
    if (t.Dims()[i] <= 1) continue;
    const auto stride = static_cast<size_t>(t.Strides()[i]);
    if (suffix && result.run == stride) {
      result.run *= t.Dims()[i];
    } else {
      suffix = false;
      result.period = std::gcd(result.period, stride);
    }
  }
  return result;
}

// A disjoint pair of modular intervals proves disjoint storage even for
// interleaved columns. An inconclusive result always takes a snapshot.
bool DisjointCopyRuns(const Tensor &dst, const Tensor &src) {
  const auto a = AnalyzeCopy(dst);
  const auto b = AnalyzeCopy(src);
  const size_t period = std::gcd(a.period, b.period);
  if (period == 0) return false;
  const size_t x = dst.StorageOffset() % period;
  const size_t y = src.StorageOffset() % period;
  const size_t delta = y >= x ? y - x : period - (x - y);
  return delta >= a.run && period - delta >= b.run;
}

// Carry the two offsets in logical order. The destination is proven unique,
// and source and destination storage ranges cannot intersect.
void CopyHostRuns(Tensor &dst, const Tensor &src, size_t run) {
  const size_t width = kDataTypeToSize.at(src.Dtype());
  auto *out = static_cast<uint8_t *>(dst.DataPtr());
  auto *in = static_cast<const uint8_t *>(src.DataPtr());
  const auto &dims = dst.Dims();
  size_t outer = dims.size();
  for (size_t n = run; n > 1; n /= dims[outer]) --outer;
  std::vector<int64_t> cursor(outer, 0);
  size_t a = 0, b = 0;
  for (size_t pos = 0; pos < dst.NumElements(); pos += run) {
    std::memcpy(out + a * width, in + b * width, run * width);
    for (size_t axis = outer; axis-- > 0;) {
      if (++cursor[axis] < dims[axis]) {
        a += dst.Strides()[axis];
        b += src.Strides()[axis];
        break;
      }
      cursor[axis] = 0;
      a -= static_cast<size_t>(dims[axis] - 1) * dst.Strides()[axis];
      b -= static_cast<size_t>(dims[axis] - 1) * src.Strides()[axis];
    }
  }
}
}  // namespace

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

  if (NumElements() == 0 || (buffer_ == src.buffer_ && offset_ == src.offset_ &&
                             strides_ == src.strides_))
    return;
  CHECK(IsNonOverlapping()) << "Cannot write into an overlapping view";
  VLOG_IF(2, !IsContiguous() || !src.IsContiguous())
      << "CopyFrom stage=" << autograd::LayoutRegion::Current()
      << " shape=" << utils::DimsToString(dims_)
      << " src_strides=" << utils::DimsToString(src.strides_)
      << " dst_strides=" << utils::DimsToString(strides_)
      << " src_offset=" << src.StorageOffset()
      << " dst_offset=" << StorageOffset() << " bytes=" << nbytes;
  auto span_bytes = [](const Tensor &tensor) {
    if (tensor.IsContiguous()) return tensor.SizeInBytes();
    size_t span = 1;
    for (size_t d = 0; d < tensor.dims_.size(); ++d)
      span += static_cast<size_t>(tensor.dims_[d] - 1) * tensor.strides_[d];
    return span * kDataTypeToSize.at(tensor.dtype_);
  };
  if (buffer_ == src.buffer_ && offset_ < src.offset_ + span_bytes(src) &&
      src.offset_ < offset_ + span_bytes(*this)) {
    if (!DisjointCopyRuns(*this, src)) {
      VLOG(2) << "CopyFrom path=snapshot reason=possible_overlap bytes="
              << nbytes;
      Tensor tmp(dims_, dtype_, dst_dev);
      tmp.CopyFrom(src);
      CopyFrom(tmp);
      return;
    }
    VLOG(2) << "CopyFrom path=direct reason=disjoint_runs bytes=" << nbytes;
  }
  if ((!IsContiguous() || !src.IsContiguous()) &&
      ((src_dev.IsCPU() && dst_dev.IsCUDA()) ||
       (dst_dev.IsCPU() && src_dev.IsCUDA()))) {
    const auto device = dst_dev.IsCPU() ? src_dev : dst_dev;
    core::DeviceGuard guard(device);
    Dispatcher::Instance().Call<void>({device.type(), "CopyHostDeviceStrided"},
                                      this, &src);
    return;
  }
  MarkModified();
  if ((!IsContiguous() || !src.IsContiguous()) && dst_dev == src_dev &&
      dst_dev.IsCUDA()) {
    core::DeviceGuard guard(dst_dev);
    if (Dispatcher::Instance().Call<bool>({dst_dev.type(), "CopyStrided"}, this,
                                          &src))
      return;
  }
  if ((!IsContiguous() || !src.IsContiguous()) &&
      (dst_dev == src_dev || dst_dev.IsCPU() || src_dev.IsCPU())) {
    const auto device = dst_dev.IsCPU() ? src_dev : dst_dev;
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *stream = impl->GetStream(device);
    auto kind = dst_dev == src_dev ? core::MemcpyKind::kD2D
                : dst_dev.IsCPU()  ? core::MemcpyKind::kD2H
                                   : core::MemcpyKind::kH2D;
    const size_t width = kDataTypeToSize.at(dtype_);
    size_t run = 1;
    for (size_t i = dims_.size(); i-- > 0;) {
      if (dims_[i] == 1) continue;
      if (strides_[i] != static_cast<int64_t>(run) ||
          src.strides_[i] != static_cast<int64_t>(run))
        break;
      run *= dims_[i];
    }
    if (dst_dev == src_dev && dst_dev.IsCPU()) {
      VLOG(2) << "CopyFrom path=host_runs block_bytes=" << run * width;
      CopyHostRuns(*this, src, run);
      return;
    }
    VLOG(2) << "CopyFrom path=fallback block_bytes=" << run * width;
    for (size_t i = 0; i < NumElements(); i += run) {
      auto *dst = static_cast<uint8_t *>(DataPtr()) +
                  width * StridedOffset(i, dims_, strides_);
      auto *from = static_cast<const uint8_t *>(src.DataPtr()) +
                   width * StridedOffset(i, dims_, src.strides_);
      impl->MemcpyAsync(dst, from, run * width, kind, stream);
    }
    return;
  }
  if (dst_dev == src_dev) {
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes, core::MemcpyKind::kD2D,
                      impl->GetStream(dst_dev));
  } else if (dst_dev.type() == Device::DeviceType::kCPU) {
    // D2H
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes, core::MemcpyKind::kD2H,
                      impl->GetStream(src_dev));
  } else if (src_dev.type() == Device::DeviceType::kCPU) {
    // H2D
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes, core::MemcpyKind::kH2D,
                      impl->GetStream(dst_dev));
  } else {
    // TODO(dcj): maybe support p2p api later
    // P2P
    //  1. D2H
    Tensor cpu_tensor(dims_, dtype_, Device());
    cpu_tensor.CopyFrom(src);
    //  2. H2D
    CopyFrom(cpu_tensor);
  }
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

namespace {
std::shared_ptr<Tensor> ApplyBinary(
    const std::shared_ptr<autograd::Function> &function,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  if (!a->GetDevice().IsCUDA() ||
      std::max(a->Dims().size(), b->Dims().size()) <= 8)
    return function->Apply({a, b})[0];
  const auto shape = BroadcastShape(a->Dims(), b->Dims());
  auto left = a->Dims() == shape ? a : a->Expand(shape);
  auto right = b->Dims() == shape ? b : b->Expand(shape);
  std::vector<int64_t> compact;
  size_t previous = 0;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] == 1) continue;
    auto joins = [&](const Tensor &tensor) {
      const auto stride = tensor.Strides()[axis];
      return shape[axis] > 0 &&
             tensor.Strides()[previous] / shape[axis] == stride &&
             tensor.Strides()[previous] % shape[axis] == 0;
    };
    if (!compact.empty() && joins(*left) && joins(*right))
      compact.back() *= shape[axis];
    else
      compact.push_back(shape[axis]);
    previous = axis;
  }
  if (compact.size() > 8) {
    VLOG(1) << function->type() << ": packing uncoalescible broadcast rank "
            << compact.size()
            << " bytes=" << left->SizeInBytes() + right->SizeInBytes();
    left = left->Contiguous();
    right = right->Contiguous();
    compact = {static_cast<int64_t>(left->NumElements())};
  }
  return function->Apply({left->View(compact), right->View(compact)})[0]->View(
      shape);
}
}  // namespace

// operator overloading
std::shared_ptr<Tensor> Tensor::Equals(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Equals>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Equals(float scalar) {
  return std::make_shared<autograd::EqualsScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Lt>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Lt(float scalar) {
  return std::make_shared<autograd::LtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Gt>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Gt(float scalar) {
  return std::make_shared<autograd::GtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Le(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Le>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Le(float scalar) {
  return std::make_shared<autograd::LeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Ge>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Ge(float scalar) {
  return std::make_shared<autograd::GeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::And(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::And>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Or(const std::shared_ptr<Tensor> &other) {
  return ApplyBinary(std::make_shared<autograd::Or>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Add(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return ApplyBinary(std::make_shared<autograd::Add>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Add(float scalar) {
  return std::make_shared<autograd::AddScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sub(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return ApplyBinary(std::make_shared<autograd::Sub>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Mul(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return ApplyBinary(std::make_shared<autograd::Mul>(), shared_from_this(),
                     other);
}

std::shared_ptr<Tensor> Tensor::Mul(float scalar) {
  return std::make_shared<autograd::MulScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Div(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return ApplyBinary(std::make_shared<autograd::Div>(), shared_from_this(),
                     other);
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
  CHECK_GE(split_size, 0);
  return std::make_shared<autograd::Split>(split_size, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &sizes, int dim) {
  return std::make_shared<autograd::Split>(sizes, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int chunks, int dim) {
  CHECK_GT(chunks, 0);
  if (dim < 0) dim += static_cast<int>(dims_.size());
  CHECK(dim >= 0 && dim < static_cast<int>(dims_.size()));
  const auto extent = dims_[dim];
  if (!extent) return Split(std::vector<int64_t>(chunks, 0), dim);
  return std::make_shared<autograd::Split>(
             extent / chunks + (extent % chunks != 0), dim)
      ->Apply({shared_from_this()});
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
    dim += dims_.size();
  }
  return std::make_shared<autograd::RepeatInterleave>(repeat, dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &shape) {
  return std::make_shared<autograd::Reshape>(shape)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::View>(dims)->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) return shared_from_this();
  return std::make_shared<autograd::Contiguous>()->Apply(
      {shared_from_this()})[0];
}

bool Tensor::IsContiguous() const { return is_contiguous_; }

int64_t Tensor::MatrixRowStride() const {
  if (dims_.size() < 2 || dims_.back() == 0) return -1;
  if (IsContiguous()) return dims_.back();
  if (dims_.back() > 1 && strides_.back() != 1) return -1;
  int64_t row_stride = -1;
  int64_t rows = 1;
  for (size_t i = dims_.size() - 1; i-- > 0;) {
    if (dims_[i] <= 1) continue;
    if (row_stride < 0) row_stride = strides_[i];
    if (row_stride < dims_.back() || strides_[i] / rows != row_stride ||
        strides_[i] % rows != 0)
      return -1;
    rows *= dims_[i];
  }
  return row_stride < 0 ? dims_.back() : row_stride;
}

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  const auto ndim = static_cast<int64_t>(dims_.size());
  if (ndim == 0) {
    CHECK((start == 0 || start == -1) && (end == 0 || end == -1));
    return View({1});
  }
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim < ndim);

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(dims_[i]);
    } else {
      flatten_size *= dims_[i];
      if (i == end_dim) {
        new_shape.push_back(flatten_size);
      }
    }
  }

  return Reshape(new_shape);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  if (dims_.empty()) {
    CHECK(dim == -1 || dim == 0);
    return View({});
  }
  std::vector<int64_t> new_shape = dims_;
  if (dim < 0) {
    dim += new_shape.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, new_shape.size());
  if (new_shape[dim] != 1) return View(new_shape);

  new_shape.erase(new_shape.begin() + dim);
  auto strides = strides_;
  strides.erase(strides.begin() + dim);
  return std::make_shared<autograd::View>(new_shape, strides)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  if (dim < 0) {
    dim += dims_.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, dims_.size());

  std::vector<int64_t> new_shape = dims_;
  new_shape.insert(new_shape.begin() + dim, 1);
  auto strides = strides_;
  int64_t stride = 1;
  if (dim < static_cast<int64_t>(dims_.size())) {
    CHECK(dims_[dim] == 0 ||
          strides_[dim] <= std::numeric_limits<int64_t>::max() / dims_[dim]);
    stride = dims_[dim] * strides_[dim];
  }
  strides.insert(strides.begin() + dim, stride);
  return std::make_shared<autograd::View>(new_shape, strides)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  return std::make_shared<autograd::Slice>(starts, ends, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  // Slice only on one dimension
  if (dim < 0) {
    dim += dims_.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, dims_.size());
  std::vector<int64_t> starts(dims_.size(), 0);
  std::vector<int64_t> ends = dims_;
  std::vector<int64_t> steps(dims_.size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  if (dim < 0) dim += static_cast<int64_t>(dims_.size());
  CHECK_GE(dim, 0);
  CHECK_LT(static_cast<size_t>(dim), dims_.size());
  if (start < 0) start += dims_[dim];
  CHECK_GE(start, 0);
  CHECK_LE(start, dims_[dim]);
  CHECK_GE(length, 0);
  CHECK_LE(length, dims_[dim] - start);
  return SliceView(dim, start, start + length);
}

std::shared_ptr<Tensor> Tensor::SliceView(int64_t dim, int64_t start,
                                          int64_t end, int64_t step) {
  return Slice(dim, start, end, step);
}

std::vector<std::shared_ptr<Tensor>> Tensor::SplitPackedQKV(
    const std::array<int64_t, 3> &widths) {
  return Split(std::vector<int64_t>(widths.begin(), widths.end()), -1);
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &shape) {
  return std::make_shared<autograd::Expand>(shape)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &order) {
  return std::make_shared<autograd::Permute>(order)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::MaskedFill(const std::shared_ptr<Tensor> &mask,
                                           float value) {
  return std::make_shared<autograd::Mask>(mask, value)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Matmul(const std::shared_ptr<Tensor> &other,
                                       bool transpose_other,
                                       bool interleave_heads) {
  auto left = shared_from_this();
  auto right = other;
  CHECK(!dims_.empty() && !other->Dims().empty());
  const bool vector_left = dims_.size() == 1;
  const bool vector_right = other->Dims().size() == 1;
  if (vector_left) left = left->Unsqueeze(0);
  if (vector_right) right = right->Unsqueeze(-1);
  const auto &ls = left->Dims(), &rs = right->Dims();
  if (ls.size() != rs.size() ||
      !std::equal(ls.begin(), ls.end() - 2, rs.begin(), rs.end() - 2)) {
    const auto batch =
        BroadcastShape({ls.begin(), ls.end() - 2}, {rs.begin(), rs.end() - 2});
    auto broadcast = [&](const std::shared_ptr<Tensor> &operand) {
      auto shape = batch;
      shape.insert(shape.end(), operand->Dims().end() - 2,
                   operand->Dims().end());
      return shape == operand->Dims() ? operand : operand->Expand(shape);
    };
    left = broadcast(left);
    right = broadcast(right);
  }
  if (left.get() != this || right.get() != other.get()) {
    auto result = left->Matmul(right, transpose_other, interleave_heads);
    if (vector_left) result = result->Squeeze(-2);
    if (vector_right) result = result->Squeeze(-1);
    return result;
  }
  if (transpose_other &&
      !Dispatcher::Instance().HasKernel(
          {GetDevice().type(), "MatmulForwardTransposedOther"})) {
    VLOG(1) << "Matmul: materializing RHS transpose because the backend "
            << "has no transposed RHS kernel, device=" << GetDevice().ToString()
            << ", bytes=" << other->SizeInBytes();
    return Matmul(other->Transpose(-2, -1));
  }
  return std::make_shared<autograd::Matmul>(transpose_other, interleave_heads)
      ->Apply({shared_from_this(), other})[0];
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

std::shared_ptr<Tensor> Tensor::grad() const { return grad_; };
void Tensor::set_grad(const std::shared_ptr<Tensor> &grad) {
  if (grad) {
    CHECK(grad->GetDevice() == GetDevice());
    CHECK(grad->Dtype() == Dtype());
    CHECK(grad->Dims() == Dims());
    grad_ = grad;
  } else {
    grad_.reset();
  }
}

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
    } else {
      grad_->Fill(0.0);
    }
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
    if (!gradient) {
      CHECK_EQ(dims_.size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype_, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->BackwardFromRoot(gradient, output_idx_);
  }
}

// Hooks and the accumulator are leaf-only. Preserve value-copy semantics
// of their shared_ptr fields by splitting the holder before mutation.
struct Tensor::LeafState {
  std::shared_ptr<autograd::AccumulateGrad> accumulator;
  std::shared_ptr<autograd::PreAccumulateGradHook> pre;
  std::shared_ptr<autograd::PostAccumulateGradHook> post;
};
Tensor::LeafState &Tensor::MutableLeafState() {
  if (!leaf_)
    leaf_ = std::make_shared<LeafState>();
  else if (leaf_.use_count() != 1)
    leaf_ = std::make_shared<LeafState>(*leaf_);
  return *leaf_;
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment

  if (!leaf_ || !leaf_->accumulator) {
    MutableLeafState().accumulator =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  }

  return leaf_->accumulator;
}

void Tensor::ResetAccumulator() {
  if (leaf_ && leaf_->accumulator) {
    MutableLeafState().accumulator.reset();
  }
}

void Tensor::RegisterPreAccumulateGradHook(
    std::shared_ptr<autograd::PreAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "pre accumulate grad hooks cannot be registered on non-leaf tensors";

  MutableLeafState().pre = hook;
}

autograd::PreAccumulateGradHook *Tensor::pre_accumulate_grad_hook() const {
  return leaf_ ? leaf_->pre.get() : nullptr;
}

void Tensor::RegisterPostAccumulateGradHook(
    std::shared_ptr<autograd::PostAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "post accumulate grad hooks cannot be registered on non-leaf tensors";

  MutableLeafState().post = hook;
}

autograd::PostAccumulateGradHook *Tensor::post_accumulate_grad_hook() const {
  return leaf_ ? leaf_->post.get() : nullptr;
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
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();
  const size_t num_bytes = num_elements * sizeof(float);

  // Prepare host buffer
  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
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
  for (size_t i = 0; i < dims_.size(); ++i) {
    header_ss << dims_[i];
    if (i != dims_.size() - 1) {
      header_ss << ", ";
    }
  }
  if (dims_.size() == 1) {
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
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();

  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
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

  const int ndim = dims_.size();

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
      step *= dims_[d];
    }
    int n = dims_[dim];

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
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << dims_[i];
  }
  if (dims_.size() == 1) {
    os << ",";
  }
  os << "))\n";
}
}  // namespace infini_train
