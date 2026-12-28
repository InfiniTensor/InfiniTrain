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
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/autograd/view_ops.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

namespace infini_train {
PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->MallocAsync(&data_, size, impl->GetStream(device));
}

TensorBuffer::~TensorBuffer() {
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void *TensorBuffer::DataPtr() { return data_; }

const void *TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : version_(std::make_shared<VersionCounter>()),
      alias_(std::make_shared<AliasState>()),
      dims_(dims),
      strides_(layout::ContiguousStrides(dims)),
      dtype_(dtype),
      requires_grad_(requires_grad) {
  num_elements_ = layout::NumElements(dims);
  const auto nbytes =
      layout::CheckedByteSize(num_elements_, kDataTypeToSize.at(dtype));
  CHECK(nbytes.has_value()) << "Tensor byte size overflow";
  storage_ = std::make_shared<Storage>(device, *nbytes);
}

Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype)
    : Tensor(dims, dtype, Device()) {}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : storage_(tensor.storage_),
      version_(tensor.version_),
      alias_(tensor.alias_),
      offset_(tensor.offset_ + offset),
      dims_(dims),
      strides_(layout::ContiguousStrides(dims)),
      num_elements_(layout::NumElements(dims)),
      dtype_(tensor.dtype_),
      is_view_(true),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  CHECK(tensor.is_contiguous_)
      << "Tensor(const Tensor&, offset, dims) requires a contiguous source; "
         "use AsStridedInternal/Contiguous() for strided views";
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_EQ(offset % elem_size, 0)
      << "byte offset must be a multiple of the element size";
  const auto nbytes = layout::CheckedByteSize(num_elements_, elem_size);
  CHECK(nbytes.has_value()) << "Tensor alias byte size overflow";
  CHECK_LE(tensor.offset_, storage_->nbytes());
  CHECK_LE(offset, storage_->nbytes() - tensor.offset_);
  CHECK_LE(*nbytes, storage_->nbytes() - tensor.offset_ - offset);
  sequence_parallel_ = tensor.sequence_parallel_;
}

Tensor::Tensor(std::shared_ptr<Storage> storage,
               std::shared_ptr<VersionCounter> version,
               std::shared_ptr<AliasState> alias, DataType dtype,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides, int64_t storage_offset)
    : storage_(std::move(storage)),
      version_(std::move(version)),
      alias_(std::move(alias)),
      offset_(static_cast<size_t>(storage_offset) * kDataTypeToSize.at(dtype)),
      dims_(dims),
      strides_(strides),
      dtype_(dtype),
      is_view_(true) {
  CHECK_EQ(dims_.size(), strides_.size());
  RefreshLayoutCache();
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : version_(std::make_shared<VersionCounter>()),
      alias_(std::make_shared<AliasState>()),
      dims_(dims),
      strides_(layout::ContiguousStrides(dims)),
      num_elements_(layout::NumElements(dims)),
      dtype_(dtype) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  const auto nbytes =
      layout::CheckedByteSize(num_elements_, kDataTypeToSize.at(dtype));
  CHECK(nbytes.has_value()) << "Tensor byte size overflow";
  storage_ = std::make_shared<Storage>(device, *nbytes);

  if (*nbytes > 0) {
    CHECK(data != nullptr) << "Tensor(const float*, ...): null data pointer";
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *stream = impl->GetStream(device);
    impl->MemcpyAsync(storage_->data(), data, storage_->nbytes(),
                      device.type() == Device::DeviceType::kCPU
                          ? core::MemcpyKind::kD2D
                          : core::MemcpyKind::kH2D,
                      stream);
    if (device.type() != Device::DeviceType::kCPU) {
      impl->SynchronizeStream(stream);
    }
  }
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype)
    : Tensor(data, dims, dtype, Device()) {}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data) {
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  CHECK(tensor.is_contiguous_) << "SetData requires a contiguous source";
  CheckWritable("SetData");
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_EQ(offset % elem_size, 0)
      << "SetData byte offset must be a multiple of the element size";
  // The offset is relative to the contiguous source, including when it is
  // itself a bucket subview. Its registered interval must cover the binding.
  const size_t bytes = SizeInBytes();
  const size_t source_bytes = tensor.SizeInBytes();
  CHECK_LE(offset, source_bytes) << "SetData offset exceeds source extent";
  CHECK_LE(bytes, source_bytes - offset) << "SetData exceeds source extent";
  CHECK_LE(tensor.offset_, tensor.storage_->nbytes());
  CHECK_LE(offset, tensor.storage_->nbytes() - tensor.offset_);
  CHECK_LE(bytes, tensor.storage_->nbytes() - tensor.offset_ - offset);

  if (preserve_data) {
    // Check writability and overlap on the exact destination subview before
    // entering NoGradGuard, so unrelated protected aliases in
    // disjoint regions of the same bucket do not block binding.
    auto new_tensor = Tensor(tensor, offset, Dims());
    new_tensor.CheckWritable("SetData");
    CHECK(!layout::HasInternalOverlap(new_tensor.Dims(), new_tensor.Strides()))
        << "SetData destination has internal overlap";
    autograd::NoGradGuard no_grad;
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  // Notify any saved references on the previous storage before rebinding.
  BumpVersion();

  // Register the root bucket's own (version_, alias_) range on its Storage so
  // writes through bound parameters propagate back to saved bucket views,
  // making bucket <-> parameter tracking bidirectional.
  const auto [bucket_lo, bucket_hi] = tensor.ByteRange();
  if (tensor.storage_ && tensor.version_) {
    tensor.storage_->RegisterRange(bucket_lo, bucket_hi, tensor.version_,
                                   tensor.alias_);
  }

  // Rebind into the bucket storage with an independent VersionCounter and
  // AliasState, and register our byte range on the shared Storage so writes
  // through overlapping bucket views (e.g. bucket.Narrow(...)) propagate
  // version increments and autograd-alias checks to this parameter, while
  // disjoint parameters in the same bucket stay independent.
  storage_ = tensor.storage_;
  offset_ = tensor.offset_ + offset;
  strides_ = layout::ContiguousStrides(dims_);
  is_view_ = true;
  RefreshLayoutCache();
  version_ = std::make_shared<VersionCounter>();
  alias_ = std::make_shared<AliasState>();
  const auto [lo, hi] = ByteRange();
  storage_->RegisterRange(lo, hi, version_, alias_);
  if (tensor.version_) {
    tensor.version_->bump();
  }
}

void Tensor::RefreshLayoutCache() {
  num_elements_ = layout::NumElements(dims_);
  is_contiguous_ = layout::IsContiguous(dims_, strides_);
}

std::pair<size_t, size_t> Tensor::ByteRange() const {
  if (!storage_ || num_elements_ == 0) {
    return {offset_, offset_};
  }
  const size_t span_bytes =
      static_cast<size_t>(layout::StorageSpan(dims_, strides_)) *
      kDataTypeToSize.at(dtype_);
  return {offset_, offset_ + span_bytes};
}

Device Tensor::GetDevice() const { return storage_->device(); }

void *Tensor::DataPtr() {
  return reinterpret_cast<uint8_t *>(storage_->data()) + offset_;
}

const void *Tensor::DataPtr() const {
  return reinterpret_cast<const uint8_t *>(storage_->data()) + offset_;
}

size_t Tensor::SizeInBytes() const {
  const auto bytes =
      layout::CheckedByteSize(num_elements_, kDataTypeToSize.at(dtype_));
  CHECK(bytes.has_value()) << "Tensor logical byte size overflow";
  return *bytes;
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }

size_t Tensor::NumElements() const { return num_elements_; }

DataType Tensor::Dtype() const { return dtype_; }

const std::shared_ptr<Storage> &Tensor::GetStorage() const { return storage_; }

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

int64_t Tensor::StorageOffset() const {
  return static_cast<int64_t>(offset_ / kDataTypeToSize.at(dtype_));
}

size_t Tensor::StorageNbytes() const {
  return storage_ ? storage_->nbytes() : 0;
}

bool Tensor::IsView() const { return is_view_; }

bool Tensor::SharesStorage(const Tensor &other) const {
  return storage_ != nullptr && storage_ == other.storage_;
}

bool Tensor::MayOverlap(const Tensor &other) const {
  if (!SharesStorage(other) || num_elements_ == 0 || other.num_elements_ == 0) {
    return false;
  }
  const auto [lo, hi] = ByteRange();
  const auto [other_lo, other_hi] = other.ByteRange();
  return lo < other_hi && other_lo < hi;
}

uint64_t Tensor::Version() const { return version_ ? version_->value() : 0; }

const std::shared_ptr<VersionCounter> &Tensor::VersionCounterPtr() const {
  return version_;
}

void Tensor::BumpVersion() {
  if (version_) {
    version_->bump();
  }
  if (storage_ && storage_->has_ranges()) {
    const auto [lo, hi] = ByteRange();
    storage_->NotifyRangeWrite(lo, hi, version_.get());
  }
}

void Tensor::MarkInAutogradGraph() {
  if (alias_) {
    alias_->MarkInAutogradGraph();
  }
}

bool Tensor::InAutogradGraph() const {
  if (alias_ && alias_->in_autograd_graph()) {
    return true;
  }
  if (storage_ && storage_->has_ranges()) {
    const auto [lo, hi] = ByteRange();
    return storage_->HasOverlappingAutogradAlias(lo, hi);
  }
  return false;
}

void Tensor::MarkReadOnly() {
  if (storage_) {
    storage_->MarkReadOnly();
  }
}

bool Tensor::IsReadOnly() const { return storage_ && storage_->is_read_only(); }

void Tensor::CheckWritable(const char *op_name) const {
  CHECK(!IsReadOnly())
      << (op_name ? op_name : "Write")
      << ": cannot perform in-place write on a read-only tensor or view";
  CHECK(!autograd::GradMode::IsEnabled() || !InAutogradGraph())
      << (op_name ? op_name : "Write")
      << ": cannot perform in-place write on a tensor or view participating in "
         "an active autograd graph; wrap intentional updates in NoGradGuard";
}

std::shared_ptr<Tensor> Tensor::AsStridedInternal(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    int64_t storage_offset) const {
  CHECK(storage_ != nullptr);
  CHECK_EQ(dims.size(), strides.size());
  CHECK_GE(storage_offset, 0) << "negative storage offset";
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GE(dims[i], 0) << "negative size in AsStridedInternal";
    CHECK_GE(strides[i], 0) << "negative strides are not supported";
  }
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  const int64_t capacity = static_cast<int64_t>(storage_->nbytes() / elem_size);
  const int64_t span = layout::StorageSpan(dims, strides);
  // Subtraction-based bounds check: prevents signed/unsigned overflow
  // and validates storage_offset even for zero-element views.
  CHECK_LE(storage_offset, capacity) << "view exceeds storage bounds";
  CHECK_LE(span, capacity - storage_offset) << "view exceeds storage bounds";
  auto view = std::shared_ptr<Tensor>(new Tensor(
      storage_, version_, alias_, dtype_, dims, strides, storage_offset));
  view->sequence_parallel_ = sequence_parallel_;
  view->is_expert_parallel_ = is_expert_parallel_;
  return view;
}

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  // Shares storage, geometry and version counter; drops autograd history.
  return AsStridedInternal(dims_, strides_, StorageOffset());
}

void Tensor::Fill(Scalar value) {
  CheckWritable("Fill");
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  if (!is_contiguous_) {
    // A permutation of one dense span touches every element exactly once.
    // The scalar is invariant under reordering. Preserve the storage offset
    // and the shared version counter when dispatching the physical fill.
    if (IsStridedViewMode() &&
        layout::IsNonOverlappingAndDense(dims_, strides_)) {
      auto span = AsStridedInternal({static_cast<int64_t>(num_elements_)}, {1},
                                    StorageOffset());
      span->Fill(value);
      return;
    }
    // A validated CUDA Fill can write the selected elements in place.
    if (!IsStridedViewMode() || device.type() != Device::DeviceType::kCUDA ||
        dims_.size() > layout::kMaxFastStridedCopyRank) {
      auto dense = std::make_shared<Tensor>(dims_, dtype_, device);
      dense->Fill(value);
      layout::StridedCopy(*this, *dense);
      return;
    }
  }
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(is_contiguous_) << "EigenMatrix requires a contiguous tensor";
  CHECK(GetDevice().IsCPU()) << "EigenMatrix requires a CPU tensor";
  CHECK(dtype_ == DataType::kFLOAT32)
      << "EigenMatrix requires a FLOAT32 tensor";
  CHECK_GE(dims_.size(), 1) << "EigenMatrix requires rank >= 1";
  CheckWritable("EigenMatrix");
  BumpVersion();
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(),
                                     int64_t{1}, std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() const {
  CHECK(is_contiguous_) << "EigenMatrix requires a contiguous tensor";
  CHECK(GetDevice().IsCPU()) << "EigenMatrix requires a CPU tensor";
  CHECK(dtype_ == DataType::kFLOAT32)
      << "EigenMatrix requires a FLOAT32 tensor";
  CHECK_GE(dims_.size(), 1) << "EigenMatrix requires rank >= 1";
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(),
                                     int64_t{1}, std::multiplies<int64_t>());
  return Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                        Eigen::RowMajor>>(
      reinterpret_cast<const float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(is_contiguous_) << "EigenVector requires a contiguous tensor";
  CHECK(GetDevice().IsCPU()) << "EigenVector requires a CPU tensor";
  CHECK(dtype_ == DataType::kFLOAT32)
      << "EigenVector requires a FLOAT32 tensor";
  CHECK_EQ(dims_.size(), 1);
  CheckWritable("EigenVector");
  BumpVersion();
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

Eigen::Map<const Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() const {
  CHECK(is_contiguous_) << "EigenVector requires a contiguous tensor";
  CHECK(GetDevice().IsCPU()) << "EigenVector requires a CPU tensor";
  CHECK(dtype_ == DataType::kFLOAT32)
      << "EigenVector requires a FLOAT32 tensor";
  CHECK_EQ(dims_.size(), 1);
  return Eigen::Map<
      const Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<const float *>(DataPtr()), 1, dims_[0]);
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = storage_->device();
  if (device == buffer_device) {
    auto new_tensor = *AsStridedInternal(dims_, strides_, StorageOffset());
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = grad_->Detach();
    }
    return new_tensor;
  }

  if (!is_contiguous_) {
    // Cross-device copies move dense bytes: gather the view first.
    Tensor dense(dims_, dtype_, buffer_device);
    layout::StridedCopy(dense, *this);
    dense.requires_grad_ = requires_grad_;
    dense.sequence_parallel_ = sequence_parallel_;
    dense.is_expert_parallel_ = is_expert_parallel_;
    dense.grad_ = grad_;
    auto result = dense.To(device);
    if (buffer_device.IsCPU() && !device.IsCPU()) {
      // The queued H2D copy borrows this local host allocation.
      core::DeviceGuard guard(device);
      auto *impl = core::GetDeviceGuardImpl(device.type());
      impl->SynchronizeStream(impl->GetStream(device));
    }
    return result;
  }

  Tensor new_tensor;
  if (device.type() == Device::DeviceType::kCPU) {
    // D2H
    new_tensor = Tensor(dims_, dtype_, Device());
    core::DeviceGuard guard(buffer_device);
    auto impl = core::GetDeviceGuardImpl(buffer_device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kD2H, impl->GetStream(buffer_device));

  } else if (buffer_device.type() == Device::DeviceType::kCPU) {
    new_tensor = Tensor(dims_, dtype_, device);
    // H2D
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kH2D, impl->GetStream(device));
  } else {
    new_tensor = Tensor(dims_, dtype_, device);
    // P2P: D2H on source stream -> sync -> H2D on destination stream -> sync
    // before host staging buffer is destroyed.
    Tensor cpu_tensor = To(Device());
    {
      core::DeviceGuard src_guard(buffer_device);
      auto *src_impl = core::GetDeviceGuardImpl(buffer_device.type());
      src_impl->SynchronizeStream(src_impl->GetStream(buffer_device));
    }
    core::DeviceGuard dst_guard(device);
    auto *dst_impl = core::GetDeviceGuardImpl(device.type());
    auto *dst_stream = dst_impl->GetStream(device);
    dst_impl->MemcpyAsync(new_tensor.DataPtr(), cpu_tensor.DataPtr(),
                          SizeInBytes(), core::MemcpyKind::kH2D, dst_stream);
    dst_impl->SynchronizeStream(dst_stream);
  }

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
    auto new_tensor = *AsStridedInternal(dims_, strides_, StorageOffset());
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = grad_->Detach();
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto new_tensor =
      *kernel.Call<std::shared_ptr<Tensor>>(shared_from_this(), dtype);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(dtype));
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
  CheckWritable("CopyFrom");

  if (!is_contiguous_ || !src.is_contiguous_ || MayOverlap(src)) {
    // Strided source/destination or overlapping storage: element-wise copy
    // with overlap staging (layout::StridedCopy bumps the version).
    layout::StridedCopy(*this, src);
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
    // P2P: D2H on source stream -> sync -> H2D on destination stream -> sync
    // before host staging buffer is destroyed.
    Tensor cpu_tensor(dims_, dtype_, Device());
    cpu_tensor.CopyFrom(src);
    {
      core::DeviceGuard src_guard(src_dev);
      auto *src_impl = core::GetDeviceGuardImpl(src_dev.type());
      src_impl->SynchronizeStream(src_impl->GetStream(src_dev));
    }
    core::DeviceGuard dst_guard(dst_dev);
    auto *dst_impl = core::GetDeviceGuardImpl(dst_dev.type());
    auto *dst_stream = dst_impl->GetStream(dst_dev);
    dst_impl->MemcpyAsync(DataPtr(), cpu_tensor.DataPtr(), nbytes,
                          core::MemcpyKind::kH2D, dst_stream);
    dst_impl->SynchronizeStream(dst_stream);
  }
  BumpVersion();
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
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_GT(rank, 0) << "Split() cannot be applied to a 0-dim tensor";
  dim = static_cast<int>(layout::WrapDim(dim, rank));
  if (IsStridedViewMode()) {
    CHECK_GT(split_size, 0) << "split_size must be positive";
    const int64_t n = dims_[dim];
    std::vector<int64_t> sizes;
    for (int64_t start = 0; start < n; start += split_size) {
      sizes.push_back(std::min<int64_t>(split_size, n - start));
    }
    if (sizes.empty()) {
      sizes.push_back(0);
    }
    return SplitWithSizes(sizes, dim);
  }
  return std::make_shared<autograd::Split>(split_size, dim)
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

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  if (!IsStridedViewMode()) {
    return std::make_shared<autograd::NoOp>(dims)->Apply(
        {shared_from_this()})[0];
  }
  const auto sizes = layout::InferSize(dims, num_elements_);
  const auto strides = layout::ComputeViewStrides(dims_, strides_, sizes);
  CHECK(strides.has_value())
      << "view size is not compatible with input tensor's size and stride (at "
         "least one dimension spans across two contiguous subspaces). Use "
         ".Reshape(...) instead.";
  return std::make_shared<autograd::ReshapeView>(sizes, *strides)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  const auto sizes = layout::InferSize(dims, num_elements_);
  if (const auto strides = layout::ComputeViewStrides(dims_, strides_, sizes)) {
    return std::make_shared<autograd::ReshapeView>(sizes, *strides)
        ->Apply({shared_from_this()})[0];
  }
  auto dense = std::make_shared<autograd::ContiguousCopy>(
                   LayoutEvent::kReshapeCopy, "Reshape")
                   ->Apply({shared_from_this()})[0];
  return std::make_shared<autograd::ReshapeView>(
             sizes, layout::ContiguousStrides(sizes))
      ->Apply({dense})[0];
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (!is_contiguous_) {
    return std::make_shared<autograd::ContiguousCopy>()->Apply(
        {shared_from_this()})[0];
  }
  if (IsStridedViewMode()) {
    // Identity: short-circuit before Function::Apply so the input's autograd
    // metadata is never rewritten.
    return shared_from_this();
  }
  return std::make_shared<autograd::NoOp>(dims_)->Apply(
      {shared_from_this()})[0];
}

bool Tensor::IsContiguous() const { return is_contiguous_; }

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  if (ndim == 0) {
    layout::WrapDim(start, 0);
    layout::WrapDim(end, 0);
    return IsStridedViewMode() ? Reshape({1}) : Contiguous()->View({1});
  }
  const int64_t start_dim = layout::WrapDim(start, ndim);
  const int64_t end_dim = layout::WrapDim(end, ndim);
  CHECK_LE(start_dim, end_dim) << "Flatten(): start_dim (" << start_dim
                               << ") must be <= end_dim (" << end_dim << ")";

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(dims_[i]);
    } else {
      const auto product = layout::CheckedMul(flatten_size, dims_[i]);
      CHECK(product.has_value()) << "Flatten dimension product overflow";
      flatten_size = *product;
      if (i == end_dim) {
        new_shape.push_back(flatten_size);
      }
    }
  }

  if (IsStridedViewMode()) {
    return Reshape(new_shape);
  }
  return Contiguous()->View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  if (IsStridedViewMode()) {
    const int64_t rank = static_cast<int64_t>(dims_.size());
    if (rank == 0) {
      // PyTorch: squeezing a 0-dim scalar on dim 0 / -1 is a view no-op.
      layout::WrapDim(dim, 0);
      return std::make_shared<autograd::ReshapeView>(std::vector<int64_t>{},
                                                     std::vector<int64_t>{})
          ->Apply({shared_from_this()})[0];
    }
    dim = layout::WrapDim(dim, rank);
    if (dims_[dim] != 1) {
      return shared_from_this();  // PyTorch: squeezing a non-1 dim is a no-op
    }
    std::vector<int64_t> new_shape = dims_;
    new_shape.erase(new_shape.begin() + dim);
    return Reshape(new_shape);
  }
  std::vector<int64_t> new_shape = dims_;
  if (dim < 0) {
    dim += new_shape.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, new_shape.size());
  CHECK_EQ(new_shape[dim], 1)
      << "Cannot squeeze dim " << dim << " because size (" << new_shape[dim]
      << ") != 1.";

  new_shape.erase(new_shape.begin() + dim);

  return Contiguous()->View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  if (dim < 0) {
    dim += dims_.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, dims_.size());

  std::vector<int64_t> new_shape = dims_;
  new_shape.insert(new_shape.begin() + dim, 1);

  if (IsStridedViewMode()) {
    return Reshape(new_shape);
  }
  return Contiguous()->View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  if (IsStridedViewMode()) {
    CHECK_EQ(starts.size(), dims_.size());
    CHECK_EQ(ends.size(), dims_.size());
    CHECK_EQ(steps.size(), dims_.size());
    std::vector<int64_t> norm_starts(dims_.size()), lengths(dims_.size());
    for (size_t d = 0; d < dims_.size(); ++d) {
      const auto range =
          layout::NormalizeSlice(dims_[d], starts[d], ends[d], steps[d]);
      norm_starts[d] = range.start;
      lengths[d] = range.length;
    }
    return std::make_shared<autograd::SliceView>(norm_starts, lengths, steps)
        ->Apply({shared_from_this()})[0];
  }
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

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  if (IsStridedViewMode()) {
    const int64_t rank = static_cast<int64_t>(dims_.size());
    const int64_t d0 = layout::WrapDim(dim0, rank);
    const int64_t d1 = layout::WrapDim(dim1, rank);
    if (rank == 0) {
      // PyTorch: transposing a 0-dim scalar on (0, 0) / (-1, -1) is a view
      // no-op (still preserves autograd via ReshapeView).
      return std::make_shared<autograd::ReshapeView>(std::vector<int64_t>{},
                                                     std::vector<int64_t>{})
          ->Apply({shared_from_this()})[0];
    }
    return std::make_shared<autograd::TransposeView>(d0, d1)->Apply(
        {shared_from_this()})[0];
  }
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_GT(rank, 0) << "Narrow() cannot be applied to a 0-dim tensor";
  dim = layout::WrapDim(dim, rank);
  const int64_t n = dims_[dim];
  CHECK(start >= -n && start <= n)
      << "Narrow(): start (" << start << ") out of range for size " << n;
  if (start < 0) {
    start += n;
  }
  CHECK(length >= 0 && length <= n - start)
      << "Narrow(): start (" << start << ") + length (" << length
      << ") exceeds dimension size (" << n << ")";
  std::vector<int64_t> starts(rank, 0), lengths = dims_, steps(rank, 1);
  starts[dim] = start;
  lengths[dim] = length;
  return std::make_shared<autograd::SliceView>(starts, lengths, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_EQ(static_cast<int64_t>(dims.size()), rank)
      << "Permute(): number of dims does not match tensor rank";
  std::vector<int64_t> perm(rank);
  std::vector<bool> seen(rank, false);
  for (int64_t i = 0; i < rank; ++i) {
    perm[i] = layout::WrapDim(dims[i], rank);
    CHECK(!seen[perm[i]]) << "Permute(): repeated dim " << perm[i];
    seen[perm[i]] = true;
  }
  return std::make_shared<autograd::PermuteView>(perm)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &sizes) {
  const int64_t ndim = static_cast<int64_t>(sizes.size());
  const int64_t tensor_dim = static_cast<int64_t>(dims_.size());
  CHECK_GE(ndim, tensor_dim)
      << "Expand(): the number of sizes provided must be >= tensor rank";
  std::vector<int64_t> out_sizes(ndim), out_strides(ndim);
  for (int64_t i = ndim - 1; i >= 0; --i) {
    const int64_t offset = ndim - 1 - i;
    const int64_t dim = tensor_dim - 1 - offset;
    int64_t size = dim >= 0 ? dims_[dim] : 1;
    int64_t stride = 0;
    if (dim >= 0) {
      stride = strides_[dim];
    } else if (i == ndim - 1) {
      stride = 1;
    } else {
      const auto prod =
          layout::CheckedMul(out_sizes[i + 1], out_strides[i + 1]);
      stride = prod.value_or(0);
    }
    int64_t target = sizes[i];
    if (target == -1) {
      CHECK_GE(dim, 0) << "Expand(): -1 is not allowed for a new leading dim";
      target = size;
    }
    CHECK_GE(target, 0) << "Expand(): invalid size " << target;
    if (size != target) {
      CHECK_EQ(size, 1) << "Expand(): expanded size (" << target
                        << ") must match existing size (" << size
                        << ") at non-singleton dimension " << i;
      size = target;
      stride = 0;
    }
    out_sizes[i] = size;
    out_strides[i] = stride;
  }
  return std::make_shared<autograd::ExpandView>(out_sizes, out_strides)
      ->Apply({shared_from_this()})[0];
}

std::vector<std::shared_ptr<Tensor>> Tensor::SplitWithSizes(
    const std::vector<int64_t> &split_sizes, int64_t dim) {
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_GT(rank, 0) << "SplitWithSizes() cannot be applied to a 0-dim tensor";
  dim = layout::WrapDim(dim, rank);
  int64_t total = 0;
  for (int64_t s : split_sizes) {
    CHECK_GE(s, 0) << "SplitWithSizes(): negative split size";
    const auto sum = layout::CheckedAdd(total, s);
    CHECK(sum.has_value()) << "SplitWithSizes(): split size sum overflow";
    total = *sum;
  }
  CHECK_EQ(total, dims_[dim])
      << "SplitWithSizes(): split sizes must sum to the dimension size";
  return std::make_shared<autograd::SplitView>(split_sizes, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks,
                                                   int64_t dim) {
  CHECK_GT(chunks, 0) << "Chunk(): chunks must be positive";
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_GT(rank, 0) << "Chunk() cannot be applied to a 0-dim tensor";
  dim = layout::WrapDim(dim, rank);
  const int64_t n = dims_[dim];
  std::vector<int64_t> sizes;
  if (n == 0) {
    sizes.assign(chunks, 0);
  } else {
    // Overflow-safe ceiling division and remaining-count loop for all positive
    // n and chunks.
    const int64_t split = (n - 1) / chunks + 1;
    for (int64_t remaining = n; remaining > 0;) {
      const int64_t sz = std::min<int64_t>(split, remaining);
      sizes.push_back(sz);
      remaining -= sz;
    }
  }
  return SplitWithSizes(sizes, dim);
}

std::vector<std::shared_ptr<Tensor>> Tensor::Unbind(int64_t dim) {
  const int64_t rank = static_cast<int64_t>(dims_.size());
  CHECK_GT(rank, 0) << "Unbind() cannot be applied to a 0-dim tensor";
  dim = layout::WrapDim(dim, rank);
  return std::make_shared<autograd::UnbindView>(dim)->Apply(
      {shared_from_this()});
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
      CHECK(GetDevice() == gradient->GetDevice())
          << "Backward gradient must be on the output device";
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->ExecuteBackwardGraph(gradient, output_idx_);
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment
  if (auto existing = grad_accumulator_.lock()) {
    return existing;
  }
  auto acc = std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  grad_accumulator_ = acc;
  return acc;
}

void Tensor::ResetAccumulator() { grad_accumulator_.reset(); }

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

  const size_t num_bytes = SizeInBytes();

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
