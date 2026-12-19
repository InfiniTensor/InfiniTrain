#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
constexpr auto kMaxElements = std::numeric_limits<int64_t>::max();

// All operands have already been checked for negativity.
int64_t CheckedProduct(int64_t a, int64_t b) {
  if (b != 0 && a > kMaxElements / b) {
    throw std::overflow_error("tensor layout product overflow");
  }
  return a * b;
}

int64_t CheckedSum(int64_t a, int64_t b) {
  if (a > kMaxElements - b) {
    throw std::overflow_error("tensor layout sum overflow");
  }
  return a + b;
}

// Only the declared argument of a synchronous kernel submission may use the
// old mutable DataPtr signature without making the storage externally mutable.
thread_local const Tensor *legacy_argument = nullptr;
struct LegacyArgument {
  explicit LegacyArgument(const Tensor *tensor)
      : previous(std::exchange(legacy_argument, tensor)) {}
  ~LegacyArgument() { legacy_argument = previous; }
  const Tensor *previous;
};

}  // namespace

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  if (!size) return;
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  impl->MallocAsync(&data_, size, stream);
  if (!data_) throw std::bad_alloc();
  if (!device.IsCPU()) {
    try {
      impl->EventCreateWithFlags(&tail_, core::EventFlag::kDisableTiming);
      impl->EventRecord(tail_, stream);
    } catch (...) {
      if (tail_) impl->EventDestroy(tail_);
      impl->FreeAsync(data_, stream);
      throw;
    }
  }
}

TensorBuffer::~TensorBuffer() {
  if (!data_) return;
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  auto *stream = impl->GetStream(device_);
  if (tail_) {
    impl->StreamWaitEvent(stream, tail_, 0);
    impl->EventDestroy(tail_);
  }
  impl->FreeAsync(data_, stream);
}

void TensorBuffer::WaitForUse() const {
  if (!tail_) return;
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->StreamWaitEvent(impl->GetStream(device_), tail_, 0);
}

void TensorBuffer::RecordUse() {
  if (!tail_) return;
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->EventRecord(tail_, impl->GetStream(device_));
}

void *TensorBuffer::DataPtr() { return data_; }
const void *TensorBuffer::DataPtr() const { return data_; }
Device TensorBuffer::GetDevice() const { return device_; }
size_t TensorBuffer::Size() const { return size_; }

void Tensor::InitLayout(const std::vector<int64_t> *strides) {
  const auto width = kDataTypeToSize.at(dtype_);
  if (storage_offset_ < 0 || (strides && strides->size() != dims_.size())) {
    throw std::invalid_argument("negative offset or stride rank mismatch");
  }
  bool empty = false;
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (dims_[i] < 0 || (strides && (*strides)[i] < 0)) {
      throw std::invalid_argument("negative tensor dimension or stride");
    }
    empty |= dims_[i] == 0;
  }

  int64_t expected = 1;
  strides_.resize(dims_.size());
  for (size_t i = dims_.size(); i-- > 0;) {
    strides_[i] = strides ? (*strides)[i] : expected;
    if (!empty && dims_[i] > 1 && strides_[i] != expected) {
      contiguous_ = false;
    }
    expected = CheckedProduct(expected, std::max<int64_t>(dims_[i], 1));
  }
  if (!empty && static_cast<uint64_t>(expected) > PTRDIFF_MAX / width) {
    throw std::overflow_error("tensor byte count overflow");
  }
  num_elements_ = empty ? 0 : expected;
  if (!buffer_) return;  // A fresh allocation will be exactly SizeInBytes().

  const auto capacity = buffer_->Size() / width;
  if (static_cast<uint64_t>(storage_offset_) > capacity) {
    throw std::out_of_range("tensor offset exceeds storage");
  }
  if (empty) return;

  // Prove that positive-stride axes have disjoint intervals. Broadcast
  // axes repeat an address and are read-only. Strides are in elements.
  int64_t span = num_elements_ - 1;
  if (!contiguous_) {
    std::vector<std::pair<int64_t, int64_t>> axes;
    for (size_t i = 0; i < dims_.size(); ++i) {
      if (dims_[i] == 1) continue;
      if (strides_[i] == 0) {
        overlapping_ = true;
      } else {
        axes.emplace_back(strides_[i], dims_[i]);
      }
    }
    std::sort(axes.begin(), axes.end());
    span = 0;
    for (const auto &[stride, size] : axes) {
      if (stride <= span) {
        throw std::invalid_argument("overlapping tensor strides");
      }
      span = CheckedSum(span, CheckedProduct(size - 1, stride));
    }
  }
  if (static_cast<uint64_t>(span) >= capacity - storage_offset_) {
    throw std::out_of_range("tensor span exceeds storage");
  }
}

Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims), dtype_(dtype), requires_grad_(requires_grad) {
  InitLayout();
  Allocate(device);
}

void Tensor::Allocate(Device device) {
  buffer_ = std::make_shared<TensorBuffer>(device, SizeInBytes());
  if (reinterpret_cast<uintptr_t>(buffer_->DataPtr()) %
      kDataTypeToSize.at(dtype_)) {
    throw std::invalid_argument("unaligned tensor allocation");
  }
}

Tensor::Tensor(const Tensor &parent, size_t offset,
               const std::vector<int64_t> &dims)
    : buffer_(parent.buffer_),
      dims_(dims),
      dtype_(parent.dtype_),
      sequence_parallel_(parent.sequence_parallel_),
      is_expert_parallel_(parent.is_expert_parallel_) {
  const auto width = kDataTypeToSize.at(dtype_);
  if (!buffer_ || !parent.IsContiguous() || offset % width != 0) {
    throw std::invalid_argument(
        "byte window requires aligned offset and contiguous parent");
  }
  if (offset > parent.SizeInBytes()) {
    throw std::out_of_range("byte offset exceeds parent");
  }
  storage_offset_ = CheckedSum(parent.storage_offset_, offset / width);
  InitLayout();
  if (SizeInBytes() > parent.SizeInBytes() - offset) {
    throw std::out_of_range("byte window exceeds parent");
  }
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : dims_(dims), dtype_(dtype) {
  InitLayout();
  if (dtype != DataType::kFLOAT32 || (!data && num_elements_)) {
    throw std::invalid_argument("expected FP32 host data");
  }
  Allocate(device);
  CopyHostData(data, true);
}

Tensor::Tensor(const Tensor &other)
    : buffer_(other.buffer_),
      storage_offset_(other.storage_offset_),
      dims_(other.dims_),
      strides_(other.strides_),
      num_elements_(other.num_elements_),
      dtype_(other.dtype_),
      contiguous_(other.contiguous_),
      overlapping_(other.overlapping_),
      copied_leaf_(other.copied_leaf_ ||
                   (other.is_leaf_ && other.requires_grad_)),
      grad_(other.grad_),
      requires_grad_(other.requires_grad_),
      sequence_parallel_(other.sequence_parallel_),
      is_expert_parallel_(other.is_expert_parallel_),
      is_leaf_(other.is_leaf_),
      grad_fn_(other.grad_fn_),
      output_idx_(other.output_idx_) {}

std::shared_ptr<Tensor::Binding> Tensor::PinBinding() {
  if (!buffer_ || buffer_->in_use_) {
    throw std::logic_error("cannot save an unbound or borrowed tensor");
  }
  auto pin = saved_binding_.lock();
  if (!pin) {
    pin = std::make_shared<Binding>();
    saved_binding_ = pin;
  }
  return pin;
}

void Tensor::CheckRebind() const {
  if ((buffer_ && buffer_->in_use_) || !saved_binding_.expired() || grad_fn_ ||
      !grad_accumulator_.expired()) {
    throw std::logic_error("cannot rebind a borrowed tensor or active graph");
  }
}

// Keep enable_shared_from_this bound to its original object.
void Tensor::Swap(Tensor &other) {
  using std::swap;
  swap(buffer_, other.buffer_);
  swap(storage_offset_, other.storage_offset_);
  swap(dims_, other.dims_);
  swap(strides_, other.strides_);
  swap(num_elements_, other.num_elements_);
  swap(dtype_, other.dtype_);
  swap(contiguous_, other.contiguous_);
  swap(overlapping_, other.overlapping_);
  swap(copied_leaf_, other.copied_leaf_);
  swap(grad_, other.grad_);
  swap(requires_grad_, other.requires_grad_);
  swap(sequence_parallel_, other.sequence_parallel_);
  swap(is_expert_parallel_, other.is_expert_parallel_);
  swap(is_leaf_, other.is_leaf_);
  swap(grad_fn_, other.grad_fn_);
  swap(output_idx_, other.output_idx_);
  swap(grad_accumulator_, other.grad_accumulator_);
  swap(pre_accumulate_grad_hook_, other.pre_accumulate_grad_hook_);
  swap(post_accumulate_grad_hook_, other.post_accumulate_grad_hook_);
  swap(grad_overwrite_once_, other.grad_overwrite_once_);
}

Tensor::Tensor(Tensor &&other) {
  other.CheckRebind();
  Swap(other);
}

Tensor &Tensor::operator=(const Tensor &other) {
  if (this != &other) {
    CheckRebind();
    Tensor copy(other);
    Swap(copy);
  }
  return *this;
}

Tensor &Tensor::operator=(Tensor &&other) {
  if (this != &other) {
    CheckRebind();
    Tensor moved(std::move(other));
    Swap(moved);
  }
  return *this;
}

std::shared_ptr<Tensor> Tensor::MakeAlias(const std::vector<int64_t> &dims,
                                          const std::vector<int64_t> &strides,
                                          int64_t offset) const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  auto alias = std::make_shared<Tensor>();
  alias->buffer_ = buffer_;
  alias->storage_offset_ = offset;
  alias->dims_ = dims;
  alias->dtype_ = dtype_;
  alias->sequence_parallel_ = sequence_parallel_;
  alias->is_expert_parallel_ = is_expert_parallel_;
  alias->InitLayout(&strides);
  return alias;
}

std::shared_ptr<Tensor> Tensor::Detach() const {
  return MakeAlias(dims_, strides_, storage_offset_);
}

void Tensor::SetData(const Tensor &parent, size_t offset, bool preserve_data) {
  CheckRebind();
  if (parent.GetDevice() != GetDevice() || parent.Dtype() != Dtype()) {
    throw std::invalid_argument("SetData device or dtype mismatch");
  }
  Tensor window(parent, offset, dims_);
  if (window.buffer_->in_use_) throw std::logic_error("borrowed target buffer");
  if (preserve_data) window.CopyFrom(*this);
  buffer_ = std::move(window.buffer_);
  strides_ = std::move(window.strides_);
  storage_offset_ = window.storage_offset_;
  contiguous_ = true;
  overlapping_ = false;
}

Device Tensor::GetDevice() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  return buffer_->GetDevice();
}

void *Tensor::LogicalStart() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  if (!num_elements_) return nullptr;
  return static_cast<uint8_t *>(buffer_->DataPtr()) +
         storage_offset_ * kDataTypeToSize.at(dtype_);
}

const void *Tensor::DataPtr() const {
  if (!IsContiguous())
    throw std::logic_error("DataPtr requires a contiguous layout");
  if (buffer_ && buffer_->in_use_ && legacy_argument != this) {
    throw std::logic_error("storage already borrowed");
  }
  return LogicalStart();
}

void *Tensor::DataPtr() {
  auto *data = const_cast<void *>(std::as_const(*this).DataPtr());
  if (data && legacy_argument != this) buffer_->externally_mutable_ = true;
  return data;
}

size_t Tensor::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }
const std::vector<int64_t> &Tensor::Strides() const { return strides_; }
int64_t Tensor::StorageOffset() const { return storage_offset_; }
size_t Tensor::RelativeByteOffset(size_t elements) const {
  if (!buffer_ || !contiguous_)
    throw std::logic_error("byte offset requires a contiguous parent");
  if (elements > num_elements_)
    throw std::out_of_range("element offset exceeds parent");
  // The full logical byte count was checked in InitLayout.
  return elements * kDataTypeToSize.at(dtype_);
}

size_t Tensor::NumElements() const { return num_elements_; }
DataType Tensor::Dtype() const { return dtype_; }
bool Tensor::IsContiguous() const { return contiguous_; }
bool Tensor::is_contiguous() const { return IsContiguous(); }

bool Tensor::SharesStorageWith(const Tensor &other) const {
  return buffer_ && buffer_ == other.buffer_;
}

uint64_t Tensor::StorageVersion() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  return buffer_->version_;
}

bool Tensor::HasExternalWriter() const {
  return buffer_ && buffer_->externally_mutable_;
}

TensorAccess::TensorAccess(const Tensor &tensor, bool write,
                           bool include_layout)
    : device(tensor.GetDevice()),
      dtype(tensor.dtype_),
      dims(include_layout ? tensor.dims_ : std::vector<int64_t>{}),
      strides(include_layout ? tensor.strides_ : std::vector<int64_t>{}),
      data(tensor.LogicalStart()),
      buffer_(tensor.buffer_),
      write_(write) {
  if (write && tensor.overlapping_) throw std::logic_error("overlapping write");
  if (buffer_->in_use_.exchange(true))
    throw std::logic_error("storage already borrowed");
  try {
    buffer_->WaitForUse();
  } catch (...) {
    buffer_->in_use_ = false;
    throw;
  }
}

TensorAccess::~TensorAccess() {
  buffer_->RecordUse();
  buffer_->in_use_ = false;
}

void *TensorAccess::MutableDataPtr() {
  if (!write_) throw std::logic_error("read-only tensor access");
  if (data && !committed_) {
    if (buffer_->version_ == UINT64_MAX)
      throw std::overflow_error("tensor version overflow");
    ++buffer_->version_;
    committed_ = true;
  }
  return const_cast<void *>(data);
}

TensorAccess Tensor::ReadLayout() const {
  return TensorAccess(*this, false, true);
}
TensorAccess Tensor::BeginWrite() { return TensorAccess(*this, true, true); }

void Tensor::Fill(Scalar value) {
  if (!IsContiguous())
    throw std::logic_error("Fill requires a contiguous target");
  auto device = GetDevice();
  if (!num_elements_) return;
  auto self = shared_from_this();
  core::DeviceGuard guard(device);
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  TensorAccess write(*this, /*write=*/true, /*include_layout=*/false);
  LegacyArgument legacy(this);
  write.MutableDataPtr();
  kernel.Call<void>(self, value);
}

void Tensor::CopyHostData(const void *data, bool initializing) {
  const auto device = GetDevice();
  if (!num_elements_) return;
  if (!data || !IsContiguous()) {
    throw std::invalid_argument(
        "host copy requires data and contiguous target");
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  TensorAccess write(*this, /*write=*/true, /*include_layout=*/false);
  if (device.IsCPU() && !initializing) {
    if (data != write.data)
      std::memmove(write.MutableDataPtr(), data, SizeInBytes());
    return;
  }
  auto *dst = initializing ? LogicalStart() : write.MutableDataPtr();
  impl->MemcpyAsync(
      dst, data, SizeInBytes(),
      device.IsCPU() ? core::MemcpyKind::kD2D : core::MemcpyKind::kH2D, stream);
  // The host source may be a temporary vector owned by the caller.
  if (!device.IsCPU()) impl->SynchronizeStream(stream);
}

void Tensor::CopyFromHost(const void *data, size_t bytes) {
  if (bytes != SizeInBytes())
    throw std::invalid_argument("host byte count mismatch");
  CopyHostData(data, false);
}

namespace {
// InitLayout has proved all relative indices and their byte displacements
// representable. Start from P, never add the storage offset a second time.
void GatherCpu(const TensorAccess &src, void *dst, size_t count) {
  const auto width = kDataTypeToSize.at(src.dtype);
  const auto *input = static_cast<const uint8_t *>(src.data);
  auto *output = static_cast<uint8_t *>(dst);
  for (size_t linear = 0; linear < count; ++linear) {
    size_t index = linear;
    size_t relative = 0;
    for (size_t i = src.dims.size(); i-- > 0;) {
      relative += (index % src.dims[i]) * src.strides[i];
      index /= src.dims[i];
    }
    std::memcpy(output + linear * width, input + relative * width, width);
  }
}
}  // namespace

void Tensor::CopyData(const Tensor &src, bool initializing) {
  const auto dst_device = GetDevice();
  const auto src_device = src.GetDevice();
  if (dims_ != src.dims_ || dtype_ != src.dtype_) {
    throw std::invalid_argument("CopyFrom shape or dtype mismatch");
  }
  if (!num_elements_) return;
  const bool shared = SharesStorageWith(src);
  if (shared && storage_offset_ == src.storage_offset_ &&
      (strides_ == src.strides_ || (IsContiguous() && src.IsContiguous()))) {
    return;
  }
  if (!IsContiguous())
    throw std::logic_error("CopyFrom requires a contiguous target");
  if (!src.IsContiguous() && !src_device.IsCPU()) {
    throw std::logic_error("strided materialization requires CPU");
  }

  const bool intersects =
      shared &&
      (!src.IsContiguous() ||
       static_cast<size_t>(std::abs(storage_offset_ - src.storage_offset_)) <
           num_elements_);
  if (intersects ||
      (!src_device.IsCPU() && !dst_device.IsCPU() &&
       dst_device != src_device) ||
      (!src.IsContiguous() && !dst_device.IsCPU())) {
    // Overlapping copies need a snapshot. Cross-accelerator copies have
    // separate device guards for the two host staging transfers.
    Tensor staging(dims_, dtype_, intersects ? src_device : Device());
    staging.CopyData(src, true);
    CopyData(staging, initializing);
    return;
  }

  const auto device = dst_device.IsCPU() ? src_device : dst_device;
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  TensorAccess write(*this, /*write=*/true, /*include_layout=*/false);
  const auto destination = [&]() {
    return initializing ? LogicalStart() : write.MutableDataPtr();
  };
  if (shared) {
    // Disjoint windows in the same buffer need just one event and version.
    impl->MemcpyAsync(destination(), src.LogicalStart(), SizeInBytes(),
                      core::MemcpyKind::kD2D, stream);
    return;
  }
  TensorAccess read(src, /*write=*/false,
                    /*include_layout=*/!src.IsContiguous());
  if (!src.IsContiguous()) {
    GatherCpu(read, destination(), num_elements_);
    return;
  }
  const auto kind = src_device == dst_device ? core::MemcpyKind::kD2D
                    : dst_device.IsCPU()     ? core::MemcpyKind::kD2H
                                             : core::MemcpyKind::kH2D;
  impl->MemcpyAsync(destination(), read.data, SizeInBytes(), kind, stream);
  if (kind != core::MemcpyKind::kD2D) impl->SynchronizeStream(stream);
}

void Tensor::CopyFrom(const Tensor &src) { CopyData(src, false); }
void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

Tensor Tensor::Convert(Device device, DataType dtype) const {
  Tensor result;
  if (device == GetDevice() && dtype == dtype_) {
    result = std::move(*Detach());
  } else if (dtype == dtype_ || !num_elements_) {
    result = Tensor(dims_, dtype, device);
    if (num_elements_) result.CopyData(*this, true);
  } else {
    core::DeviceGuard guard(device);
    auto input = Detach()->Contiguous();
    TensorAccess read(*input, /*write=*/false, /*include_layout=*/false);
    LegacyArgument legacy(input.get());
    auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
    auto output = kernel.Call<std::shared_ptr<Tensor>>(input, dtype);
    output->buffer_->RecordUse();
    result = *output;
  }
  result.copied_leaf_ = copied_leaf_;
  result.requires_grad_ = requires_grad_;
  result.sequence_parallel_ = sequence_parallel_;
  result.is_expert_parallel_ = is_expert_parallel_;
  if (grad_)
    result.grad_ = std::make_shared<Tensor>(grad_->Convert(device, dtype));
  return result;
}

Tensor Tensor::To(Device device) { return Convert(device, dtype_); }
Tensor Tensor::To(DataType dtype) { return Convert(GetDevice(), dtype); }

class Tensor::ContiguousCopy final : public autograd::Function {
 public:
  ContiguousCopy() : Function("ContiguousCopy") {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs.front()->CopyLogical()};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    // Identity in logical coordinates. Do not hand a borrowed seed to an
    // accumulator that may update its first incoming contribution in place.
    return {grad_outputs.front()->CopyLogical()};
  }
};

std::shared_ptr<Tensor> Tensor::CopyLogical() const {
  auto result = std::make_shared<Tensor>(dims_, dtype_, GetDevice());
  result->CopyData(*this, true);
  result->sequence_parallel_ = sequence_parallel_;
  result->is_expert_parallel_ = is_expert_parallel_;
  return result;
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  auto self = weak_from_this().lock();
  if (!self || !buffer_)
    throw std::logic_error("Contiguous requires a shared tensor");
  if (IsContiguous()) return self;
  if (!GetDevice().IsCPU())
    throw std::logic_error("strided materialization requires CPU");
  return std::make_shared<ContiguousCopy>()->Apply({self})[0];
}

std::shared_ptr<Tensor> Tensor::contiguous() { return Contiguous(); }

}  // namespace infini_train
