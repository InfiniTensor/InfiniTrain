#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/affine_layout_lowerer.h"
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
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"

namespace infini_train {
namespace {

// Waits on the host for all work queued on `stream` up to this point without
// triggering a full-device synchronize (which can flush caching allocators).
void WaitForStreamOnHost(Device device, core::Stream *stream) {
  if (device.type() == Device::DeviceType::kCPU) {
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  core::Event *ev = nullptr;
  impl->EventCreateWithFlags(&ev, core::EventFlag::kDisableTiming);
  impl->EventRecord(ev, stream);
  while (true) {
    const auto status = impl->EventQuery(ev);
    if (status == core::RuntimeStatus::kSuccess) {
      break;
    }
    CHECK(status == core::RuntimeStatus::kNotReady)
        << "WaitForStreamOnHost EventQuery failed: "
        << core::RuntimeStatusToString(status);
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  impl->EventDestroy(ev);
}

// Creates a layout-preserving shared_ptr alias to an existing Tensor without
// requiring the caller's Tensor to be managed by shared_from_this().
std::shared_ptr<Tensor> MakeLayoutAlias(const Tensor &tensor) {
  return std::make_shared<Tensor>(tensor.GetStorage(), tensor.StorageOffset(),
                                  tensor.Dims(), tensor.Strides(),
                                  tensor.Dtype());
}

// Materializes a contiguous CPU copy of a non-contiguous device tensor by
// copying only the minimal storage span to host and running CPU Contiguous.
std::shared_ptr<Tensor> MaterializeContiguousOnCpu(const Tensor &src) {
  const Device src_dev = src.GetDevice();
  const size_t elem_size = kDataTypeToSize.at(src.Dtype());
  if (src.NumElements() == 0) {
    return std::make_shared<Tensor>(src.Dims(), src.Dtype(), Device());
  }
  if (src_dev.type() == Device::DeviceType::kCPU) {
    if (src.IsContiguous()) {
      auto out = std::make_shared<Tensor>(src.Dims(), src.Dtype(), Device());
      std::memcpy(out->DataPtr(), src.DataPtr(), src.SizeInBytes());
      return out;
    }
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "Contiguous"}, MakeLayoutAlias(src));
  }

  const int64_t min_idx = src.StorageOffset();
  const int64_t max_idx =
      ComputeMaxElementIndex(src.Dims(), src.Strides(), min_idx);
  const size_t span_bytes =
      static_cast<size_t>(max_idx - min_idx + 1) * elem_size;

  auto host_buf = std::make_shared<TensorBuffer>(Device(), span_bytes);
  {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    auto *stream = impl->GetStream(src_dev);
    impl->MemcpyAsync(host_buf->DataPtr(), src.DataPtr(), span_bytes,
                      core::MemcpyKind::kD2H, stream);
    WaitForStreamOnHost(src_dev, stream);
  }
  auto host_view = std::make_shared<Tensor>(host_buf, 0, src.Dims(),
                                            src.Strides(), src.Dtype());
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Contiguous"}, host_view);
}

// Materializes a contiguous copy of src on src's own device. Uses the backend's
// Contiguous kernel when registered, otherwise falls back via host staging.
std::shared_ptr<Tensor> MaterializeContiguousOnDevice(const Tensor &src) {
  const Device src_dev = src.GetDevice();
  if (src.NumElements() == 0) {
    return std::make_shared<Tensor>(src.Dims(), src.Dtype(), src_dev);
  }
  if (Dispatcher::Instance().HasKernel({src_dev.type(), "Contiguous"})) {
    core::DeviceGuard guard(src_dev);
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {src_dev.type(), "Contiguous"}, MakeLayoutAlias(src));
  }
  if (auto lowered = LowerToContiguousOnDevice(src)) {
    return lowered;
  }
  auto cpu_contig = MaterializeContiguousOnCpu(src);
  auto dst = std::make_shared<Tensor>(src.Dims(), src.Dtype(), src_dev);
  core::DeviceGuard guard(src_dev);
  auto *impl = core::GetDeviceGuardImpl(src_dev.type());
  auto *stream = impl->GetStream(src_dev);
  impl->MemcpyAsync(dst->DataPtr(), cpu_contig->DataPtr(), dst->SizeInBytes(),
                    core::MemcpyKind::kH2D, stream);
  WaitForStreamOnHost(src_dev, stream);
  return dst;
}

}  // namespace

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

uint64_t TensorBuffer::Version() const {
  return version_.load(std::memory_order_acquire);
}

void TensorBuffer::BumpVersion() {
  version_.fetch_add(1, std::memory_order_seq_cst);
  if (has_cast_cache_.load(std::memory_order_seq_cst)) {
    std::lock_guard<std::mutex> lock(cast_cache_mutex_);
    if (cast_cache_buf_ &&
        cast_cache_version_ != version_.load(std::memory_order_acquire)) {
      cast_cache_buf_.reset();
    }
    if (!cast_cache_buf_) {
      has_cast_cache_.store(false, std::memory_order_release);
    }
  }
}

void TensorBuffer::MarkRequestedCastDtype(DataType dtype) {
  uint8_t bit = 0;
  if (dtype == DataType::kBFLOAT16) {
    bit = 1;
  } else if (dtype == DataType::kFLOAT16) {
    bit = 2;
  } else {
    return;
  }
  if ((requested_cast_mask_.load(std::memory_order_relaxed) & bit) == 0) {
    requested_cast_mask_.fetch_or(bit, std::memory_order_relaxed);
  }
}

std::optional<DataType> TensorBuffer::SingleRequestedCastDtype() const {
  const uint8_t mask = requested_cast_mask_.load(std::memory_order_relaxed);
  if (mask == 1) {
    return DataType::kBFLOAT16;
  }
  if (mask == 2) {
    return DataType::kFLOAT16;
  }
  return std::nullopt;
}

std::shared_ptr<TensorBuffer> TensorBuffer::LookupCastCache(
    DataType dtype, uint64_t expected_version) const {
  if (!has_cast_cache_.load(std::memory_order_acquire)) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(cast_cache_mutex_);
  if (!cast_cache_buf_ || cast_cache_dtype_ != dtype ||
      cast_cache_version_ != expected_version ||
      version_.load(std::memory_order_acquire) != expected_version) {
    return nullptr;
  }
  return cast_cache_buf_;
}

std::pair<std::shared_ptr<TensorBuffer>, uint64_t>
TensorBuffer::DetachOrAllocCastCache(DataType dtype, size_t expected_bytes) {
  std::shared_ptr<TensorBuffer> reusable;
  uint64_t new_version = 0;
  {
    std::lock_guard<std::mutex> lock(cast_cache_mutex_);
    new_version = version_.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (cast_cache_buf_) {
      if (cast_cache_dtype_ == dtype &&
          cast_cache_buf_->Size() == expected_bytes &&
          cast_cache_buf_.use_count() == 1) {
        reusable = std::move(cast_cache_buf_);
        reusable->BumpVersion();
      } else {
        cast_cache_buf_.reset();
      }
    }
    has_cast_cache_.store(false, std::memory_order_release);
  }
  if (!reusable) {
    reusable = std::make_shared<TensorBuffer>(device_, expected_bytes);
  }
  return {std::move(reusable), new_version};
}

void TensorBuffer::PublishCastCache(DataType dtype,
                                    std::shared_ptr<TensorBuffer> buf,
                                    uint64_t expected_version) {
  if (!buf) {
    return;
  }
  std::lock_guard<std::mutex> lock(cast_cache_mutex_);
  if (cast_cache_buf_ &&
      cast_cache_version_ == version_.load(std::memory_order_acquire) &&
      expected_version != cast_cache_version_) {
    return;
  }
  has_cast_cache_.store(true, std::memory_order_seq_cst);
  if (version_.load(std::memory_order_seq_cst) != expected_version) {
    if (!cast_cache_buf_) {
      has_cast_cache_.store(false, std::memory_order_release);
    }
    return;
  }
  cast_cache_buf_ = std::move(buf);
  cast_cache_dtype_ = dtype;
  cast_cache_version_ = expected_version;
}

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims),
      strides_(ComputeContiguousStrides(dims)),
      num_elements_(static_cast<size_t>(ComputeNumElements(dims))),
      dtype_(dtype),
      is_contiguous_(true),
      requires_grad_(requires_grad) {
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : buffer_(tensor.buffer_),
      dims_(dims),
      strides_(ComputeContiguousStrides(dims)),
      num_elements_(static_cast<size_t>(ComputeNumElements(dims))),
      dtype_(tensor.dtype_),
      is_contiguous_(true),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_EQ(offset % elem_size, 0U)
      << "Tensor byte offset " << offset << " must be aligned to element size "
      << elem_size;
  storage_offset_ =
      tensor.storage_offset_ + static_cast<int64_t>(offset / elem_size);
  if (num_elements_ > 0) {
    const int64_t max_idx =
        ComputeMaxElementIndex(dims_, strides_, storage_offset_);
    CHECK_LE(static_cast<size_t>(max_idx + 1) * elem_size, buffer_->Size());
  } else {
    CHECK_LE(static_cast<size_t>(storage_offset_) * elem_size, buffer_->Size());
  }
  sequence_parallel_ = tensor.sequence_parallel_;
}

Tensor::Tensor(std::shared_ptr<Storage> storage, int64_t storage_offset,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides, DataType dtype)
    : buffer_(std::move(storage)),
      storage_offset_(storage_offset),
      dims_(dims),
      strides_(strides),
      num_elements_(static_cast<size_t>(ComputeNumElements(dims))),
      dtype_(dtype),
      is_contiguous_(IsContiguousLayout(dims, strides)) {
  CHECK_NOTNULL(buffer_);
  CHECK_EQ(dims_.size(), strides_.size())
      << "Tensor dims and strides rank mismatch: " << dims_.size() << " vs "
      << strides_.size();
  CHECK_GE(storage_offset_, 0)
      << "Tensor storage_offset must be non-negative: " << storage_offset_;
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  if (num_elements_ > 0) {
    const int64_t max_idx =
        ComputeMaxElementIndex(dims_, strides_, storage_offset_);
    CHECK_LE(static_cast<size_t>(max_idx + 1) * elem_size, buffer_->Size())
        << "Strided tensor view exceeds underlying storage bounds";
  } else {
    CHECK_LE(static_cast<size_t>(storage_offset_) * elem_size, buffer_->Size())
        << "Empty tensor storage_offset exceeds underlying storage bounds";
  }
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : dims_(dims),
      strides_(ComputeContiguousStrides(dims)),
      num_elements_(static_cast<size_t>(ComputeNumElements(dims))),
      dtype_(dtype),
      is_contiguous_(true) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);

  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->MemcpyAsync(buffer_->DataPtr(), data, buffer_->Size(),
                    device.type() == Device::DeviceType::kCPU
                        ? core::MemcpyKind::kD2D
                        : core::MemcpyKind::kH2D,
                    impl->GetStream(device));
}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data) {
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_EQ(offset % elem_size, 0U)
      << "Tensor::SetData byte offset must be aligned to element size";
  const int64_t new_offset =
      tensor.storage_offset_ + static_cast<int64_t>(offset / elem_size);
  CHECK_LE(static_cast<size_t>(new_offset) * elem_size + SizeInBytes(),
           tensor.buffer_->Size());

  if (preserve_data) {
    // Create a view of original tensor buffer
    auto new_tensor = Tensor(tensor, offset, Dims());
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  buffer_ = tensor.buffer_;
  storage_offset_ = new_offset;
  strides_ = ComputeContiguousStrides(dims_);
  is_contiguous_ = true;
}

Device Tensor::GetDevice() const { return buffer_->GetDevice(); }

void *Tensor::DataPtr() {
  return reinterpret_cast<uint8_t *>(buffer_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * kDataTypeToSize.at(dtype_);
}

const void *Tensor::DataPtr() const {
  return reinterpret_cast<const uint8_t *>(buffer_->DataPtr()) +
         static_cast<size_t>(storage_offset_) * kDataTypeToSize.at(dtype_);
}

size_t Tensor::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

int64_t Tensor::StorageOffset() const { return storage_offset_; }

const std::shared_ptr<Storage> &Tensor::GetStorage() const { return buffer_; }

bool Tensor::SharesStorageWith(const Tensor &other) const {
  return buffer_ != nullptr && buffer_.get() == other.buffer_.get();
}

size_t Tensor::NumElements() const { return num_elements_; }

DataType Tensor::Dtype() const { return dtype_; }

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  auto detached = std::make_shared<Tensor>(buffer_, storage_offset_, dims_,
                                           strides_, dtype_);
  detached->sequence_parallel_ = sequence_parallel_;
  detached->is_expert_parallel_ = is_expert_parallel_;
  return detached;
}

void Tensor::Fill(Scalar value) {
  CHECK(!HasInternalOverlap(dims_, strides_))
      << "Tensor::Fill does not support tensors with internal storage overlap";
  if (buffer_ && num_elements_ > 0) {
    buffer_->BumpVersion();
  }
  auto device = GetDevice();
  if (!IsContiguous()) {
    if (device.type() != Device::DeviceType::kCPU &&
        device.type() != Device::DeviceType::kCUDA) {
      auto tmp = std::make_shared<Tensor>(dims_, dtype_, device);
      tmp->Fill(value);
      CopyFrom(*tmp);
      return;
    }
    StrideFeedback::Instance().RecordZeroCopyHit("Fill");
  }
  core::DeviceGuard guard(device);
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous()) << "Tensor::EigenMatrix requires a contiguous tensor";
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous()) << "Tensor::EigenVector requires a contiguous tensor";
  CHECK_EQ(dims_.size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    Tensor new_tensor(buffer_, storage_offset_, dims_, strides_, dtype_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_shared<Tensor>(
          grad_->buffer_, grad_->storage_offset_, grad_->dims_, grad_->strides_,
          grad_->dtype_);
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
    Tensor new_tensor(buffer_, storage_offset_, dims_, strides_, dtype_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_shared<Tensor>(
          grad_->buffer_, grad_->storage_offset_, grad_->dims_, grad_->strides_,
          grad_->dtype_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  auto src = shared_from_this();
  if (!IsContiguous()) {
    if (device.type() != Device::DeviceType::kCPU &&
        device.type() != Device::DeviceType::kCUDA) {
      src = EnsureContiguous("Cast", FallbackReason::kUnadaptedOp);
    } else {
      StrideFeedback::Instance().RecordZeroCopyHit("Cast");
    }
  }
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto new_tensor = *kernel.Call<std::shared_ptr<Tensor>>(src, dtype);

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
  CHECK(!HasInternalOverlap(dims_, strides_))
      << "Tensor::CopyFrom destination tensor has internal memory overlap";

  const size_t nbytes = SizeInBytes();
  if (nbytes == 0) {
    return;
  }
  if (buffer_) {
    buffer_->BumpVersion();
  }
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();

  if (dst_dev == src_dev && SharesStorageWith(src)) {
    if (storage_offset_ == src.storage_offset_ && dims_ == src.dims_ &&
        strides_ == src.strides_) {
      return;
    }
    const int64_t dst_min = storage_offset_;
    const int64_t dst_max = ComputeMaxElementIndex(dims_, strides_, dst_min);
    const int64_t src_min = src.storage_offset_;
    const int64_t src_max =
        ComputeMaxElementIndex(src.dims_, src.strides_, src_min);
    if (dst_min <= src_max && src_min <= dst_max) {
      auto snapshot = MaterializeContiguousOnDevice(src);
      CopyFrom(*snapshot);
      return;
    }
  }

  if (IsContiguous() && src.IsContiguous()) {
    if (dst_dev == src_dev) {
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes,
                        core::MemcpyKind::kD2D, impl->GetStream(dst_dev));
    } else if (dst_dev.type() == Device::DeviceType::kCPU) {
      // D2H
      core::DeviceGuard guard(src_dev);
      auto *impl = core::GetDeviceGuardImpl(src_dev.type());
      impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes,
                        core::MemcpyKind::kD2H, impl->GetStream(src_dev));
    } else if (src_dev.type() == Device::DeviceType::kCPU) {
      // H2D
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      impl->MemcpyAsync(DataPtr(), src.DataPtr(), nbytes,
                        core::MemcpyKind::kH2D, impl->GetStream(dst_dev));
    } else {
      // TODO(dcj): maybe support p2p api later
      // P2P: D2H then H2D; wait on each stream so cpu_tensor stays alive.
      Tensor cpu_tensor(dims_, dtype_, Device());
      cpu_tensor.CopyFrom(src);
      WaitForStreamOnHost(
          src_dev,
          core::GetDeviceGuardImpl(src_dev.type())->GetStream(src_dev));
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      auto *dst_stream = impl->GetStream(dst_dev);
      impl->MemcpyAsync(DataPtr(), cpu_tensor.DataPtr(), nbytes,
                        core::MemcpyKind::kH2D, dst_stream);
      WaitForStreamOnHost(dst_dev, dst_stream);
    }
    return;
  }

  // At least one of dst/src is non-contiguous.
  if (dst_dev == src_dev) {
    if (Dispatcher::Instance().HasKernel({dst_dev.type(), "CopyStrided"})) {
      core::DeviceGuard guard(dst_dev);
      Dispatcher::Instance().Call<void>({dst_dev.type(), "CopyStrided"},
                                        MakeLayoutAlias(*this),
                                        MakeLayoutAlias(src));
      return;
    }
    if (LowerCopyStridedOnDevice(*this, src)) {
      return;
    }
    // Fallback for backends without CopyStrided: stage via CPU.
    auto cpu_src = MaterializeContiguousOnCpu(src);
    if (IsContiguous()) {
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      auto *dst_stream = impl->GetStream(dst_dev);
      impl->MemcpyAsync(DataPtr(), cpu_src->DataPtr(), nbytes,
                        core::MemcpyKind::kH2D, dst_stream);
      WaitForStreamOnHost(dst_dev, dst_stream);
      return;
    }
    const size_t elem_size = kDataTypeToSize.at(dtype_);
    const int64_t min_idx = storage_offset_;
    const int64_t max_idx = ComputeMaxElementIndex(dims_, strides_, min_idx);
    const size_t span_bytes =
        static_cast<size_t>(max_idx - min_idx + 1) * elem_size;
    auto host_buf = std::make_shared<TensorBuffer>(Device(), span_bytes);
    {
      core::DeviceGuard guard(dst_dev);
      auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
      auto *dst_stream = impl->GetStream(dst_dev);
      impl->MemcpyAsync(host_buf->DataPtr(), DataPtr(), span_bytes,
                        core::MemcpyKind::kD2H, dst_stream);
      WaitForStreamOnHost(dst_dev, dst_stream);
    }
    auto host_dst =
        std::make_shared<Tensor>(host_buf, 0, dims_, strides_, dtype_);
    Dispatcher::Instance().Call<void>({Device::DeviceType::kCPU, "CopyStrided"},
                                      host_dst, cpu_src);
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    auto *dst_stream = impl->GetStream(dst_dev);
    impl->MemcpyAsync(DataPtr(), host_buf->DataPtr(), span_bytes,
                      core::MemcpyKind::kH2D, dst_stream);
    WaitForStreamOnHost(dst_dev, dst_stream);
    return;
  }

  // Cross-device copy with at least one non-contiguous operand.
  std::shared_ptr<Tensor> contig_src;
  if (src.IsContiguous()) {
    contig_src = MakeLayoutAlias(src);
  } else if (dst_dev.type() == Device::DeviceType::kCPU &&
             !Dispatcher::Instance().HasKernel(
                 {src_dev.type(), "Contiguous"})) {
    contig_src = MaterializeContiguousOnCpu(src);
  } else {
    contig_src = MaterializeContiguousOnDevice(src);
  }

  if (IsContiguous()) {
    CopyFrom(*contig_src);
  } else {
    Tensor dst_staging(dims_, dtype_, dst_dev);
    dst_staging.CopyFrom(*contig_src);
    CopyFrom(dst_staging);
  }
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
    dim += dims_.size();
  }
  return std::make_shared<autograd::Split>(split_size, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &split_sizes, int dim) {
  if (dim < 0) {
    dim += static_cast<int>(dims_.size());
  }
  return std::make_shared<autograd::Split>(split_sizes, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks,
                                                   int64_t dim) {
  CHECK_GT(chunks, 0) << "Tensor::Chunk requires chunks > 0, got " << chunks;
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  if (dim < 0) {
    dim += ndim;
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, ndim);
  const int64_t dim_size = dims_[dim];
  if (dim_size == 0) {
    return {Slice(dim, 0, 0, 1)};
  }
  const int64_t split_size = (dim_size + chunks - 1) / chunks;
  return Split(static_cast<int>(split_size), static_cast<int>(dim));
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

std::shared_ptr<Tensor> Tensor::AsStrided(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    std::optional<int64_t> storage_offset) const {
  const int64_t target_offset = storage_offset.value_or(storage_offset_);
  auto view =
      std::make_shared<Tensor>(buffer_, target_offset, dims, strides, dtype_);
  view->sequence_parallel_ = sequence_parallel_;
  view->is_expert_parallel_ = is_expert_parallel_;
  return view;
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::NoOp>(dims)->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  const auto target_dims = InferViewShape(dims_, dims);
  if (ComputeViewStrides(dims_, strides_, target_dims).has_value()) {
    return View(target_dims);
  }
  return Contiguous()->View(target_dims);
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Expand>(dims)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) {
    return shared_from_this();
  }
  return std::make_shared<autograd::Contiguous>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::EnsureContiguous(const std::string &op_name,
                                                 FallbackReason reason,
                                                 const std::string &detail) {
  if (IsContiguous()) {
    return shared_from_this();
  }
  StrideFeedback::Instance().RecordFallback(op_name, reason, dims_, strides_,
                                            detail, kDataTypeToDesc.at(dtype_),
                                            GetDevice().ToString());
  return MaterializeContiguousOnDevice(*this);
}

bool Tensor::IsContiguous() const { return is_contiguous_; }

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  auto ndim = dims_.size();
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim <= ndim);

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

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  if (dim < 0) {
    dim += dims_.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, dims_.size());

  std::vector<int64_t> new_shape = dims_;
  new_shape.insert(new_shape.begin() + dim, 1);

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  if (dim < 0) {
    dim += ndim;
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, ndim);
  if (start < 0) {
    start += dims_[dim];
  }
  CHECK_GE(start, 0);
  CHECK_GE(length, 0);
  CHECK_LE(start + length, dims_[dim]);
  return Slice(dim, start, start + length, 1);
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

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Permute>(dims)->Apply(
      {shared_from_this()})[0];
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
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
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

std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
  os << "Tensor(data_ptr=" << static_cast<const void *>(tensor.DataPtr())
     << ", dims=" << FormatInt64Vector(tensor.Dims())
     << ", strides=" << FormatInt64Vector(tensor.Strides())
     << ", offset=" << tensor.StorageOffset()
     << ", dtype=" << kDataTypeToDesc.at(tensor.Dtype())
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
