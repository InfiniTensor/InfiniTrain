#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/layout.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
namespace {

size_t CheckedTensorBytes(size_t elements, DataType dtype) {
  const auto item_size = kDataTypeToSize.at(dtype);
  if (elements > std::numeric_limits<size_t>::max() / item_size) {
    throw std::overflow_error("Tensor byte size overflows size_t");
  }
  return elements * item_size;
}

TensorLayout DenseAliasLayout(const Tensor &tensor, size_t byte_offset,
                              const std::vector<int64_t> &dims) {
  if (!tensor.IsContiguous()) {
    throw std::invalid_argument(
        "Dense storage aliases require contiguous input");
  }
  const auto item_size = kDataTypeToSize.at(tensor.Dtype());
  if (byte_offset % item_size != 0) {
    throw std::invalid_argument("Tensor byte offset must be element-aligned");
  }
  const auto capacity = tensor.Storage().Size() / item_size;
  if (tensor.StorageOffset() > capacity ||
      byte_offset / item_size > capacity - tensor.StorageOffset()) {
    throw std::out_of_range("Tensor alias offset exceeds storage");
  }
  const TensorLayout dense(dims);
  TensorLayout result(dims, dense.Strides(),
                      tensor.StorageOffset() + byte_offset / item_size);
  if (result.RequiredStorageElements() > capacity) {
    throw std::out_of_range("Tensor alias exceeds storage");
  }
  return result;
}

}  // namespace

PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device),
      size_(size),
      version_(std::make_shared<std::atomic<uint64_t>>(0)) {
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

std::shared_ptr<const std::atomic<uint64_t>> TensorBuffer::VersionCounter()
    const {
  return version_;
}

void TensorBuffer::BumpVersion() {
  version_->fetch_add(1, std::memory_order_relaxed);
}

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : layout_(dims), dtype_(dtype), requires_grad_(requires_grad) {
  buffer_ = std::make_shared<TensorBuffer>(
      device, CheckedTensorBytes(NumElements(), dtype));
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : buffer_(tensor.buffer_),
      layout_(DenseAliasLayout(tensor, offset, dims)),
      dtype_(tensor.dtype_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  sequence_parallel_ = tensor.sequence_parallel_;
}

Tensor::Tensor(const Tensor &tensor, const TensorLayout &layout)
    : buffer_(tensor.buffer_),
      layout_(layout),
      dtype_(tensor.dtype_),
      sequence_parallel_(tensor.sequence_parallel_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  const auto capacity = buffer_->Size() / kDataTypeToSize.at(dtype_);
  if (layout_.NumElements() == 0 && layout_.StorageOffset() > capacity)
    layout_ = TensorLayout(layout_.Sizes(), layout_.Strides(), capacity);
  if (layout_.RequiredStorageElements() > capacity)
    throw std::out_of_range("Tensor view exceeds storage capacity");
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : layout_(dims), dtype_(dtype) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  buffer_ = std::make_shared<TensorBuffer>(
      device, CheckedTensorBytes(NumElements(), dtype));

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
  const auto new_layout = DenseAliasLayout(tensor, offset, Dims());

  if (preserve_data) {
    // Create a view of original tensor buffer
    auto new_tensor = Tensor(tensor, offset, Dims());
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  BumpVersion();
  buffer_ = tensor.buffer_;
  layout_ = new_layout;
}

Device Tensor::GetDevice() const { return buffer_->GetDevice(); }

void *Tensor::DataPtr() {
  auto *base = reinterpret_cast<uint8_t *>(buffer_->DataPtr());
  return StorageOffset() == 0
             ? base
             : base + CheckedTensorBytes(StorageOffset(), dtype_);
}

const void *Tensor::DataPtr() const {
  const auto *base = reinterpret_cast<const uint8_t *>(buffer_->DataPtr());
  return StorageOffset() == 0
             ? base
             : base + CheckedTensorBytes(StorageOffset(), dtype_);
}

size_t Tensor::SizeInBytes() const {
  return CheckedTensorBytes(NumElements(), dtype_);
}

const std::vector<int64_t> &Tensor::Dims() const { return layout_.Sizes(); }

const std::vector<int64_t> &Tensor::Strides() const {
  return layout_.Strides();
}

const TensorLayout &Tensor::Layout() const { return layout_; }

size_t Tensor::StorageOffset() const { return layout_.StorageOffset(); }

const TensorBuffer &Tensor::Storage() const { return *buffer_; }

void Tensor::BumpVersion() { buffer_->BumpVersion(); }

size_t Tensor::NumElements() const { return layout_.NumElements(); }

DataType Tensor::Dtype() const { return dtype_; }

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(*this, layout_);
}

void Tensor::Fill(Scalar value) {
  if (NumElements() == 0) return;
  if (!layout_.IsNonOverlapping())
    throw std::invalid_argument("Fill cannot write an overlapping tensor view");
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous()) << "EigenMatrix requires contiguous layout";
  const int64_t bs = std::accumulate(Dims().rbegin() + 1, Dims().rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *Dims().rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous()) << "EigenVector requires contiguous layout";
  CHECK_EQ(Dims().size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, Dims()[0]);
}

Tensor Tensor::To(Device device) {
  if (!IsContiguous() && device != GetDevice()) {
    auto result = DenseCopy()->To(device);
    result.requires_grad_ = requires_grad_;
    result.sequence_parallel_ = sequence_parallel_;
    result.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) result.grad_ = std::make_shared<Tensor>(grad_->To(device));
    return result;
  }
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, layout_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_unique<Tensor>(*grad_.get(), grad_->layout_);
    }
    return new_tensor;
  }

  Tensor new_tensor;
  if (device.type() == Device::DeviceType::kCPU) {
    // D2H
    new_tensor = Tensor(Dims(), dtype_, Device());
    core::DeviceGuard guard(buffer_device);
    auto impl = core::GetDeviceGuardImpl(buffer_device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kD2H, impl->GetStream(buffer_device));

  } else if (buffer_device.type() == Device::DeviceType::kCPU) {
    new_tensor = Tensor(Dims(), dtype_, device);
    // H2D
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kH2D, impl->GetStream(device));
  } else {
    new_tensor = Tensor(Dims(), dtype_, device);
    // P2P
    //  1. D2H
    Tensor cpu_tensor = To(Device());
    //  2. H2D
    // FIXME: Use the destination device for the guard, runtime implementation,
    // and stream when cross-backend copies are supported.
    core::DeviceGuard guard(buffer_device);
    auto *impl = core::GetDeviceGuardImpl(buffer_device.type());
    impl->MemcpyAsync(new_tensor.DataPtr(), cpu_tensor.DataPtr(), SizeInBytes(),
                      core::MemcpyKind::kH2D, impl->GetStream(buffer_device));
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
    auto new_tensor = Tensor(*this, layout_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_unique<Tensor>(*grad_.get(), grad_->layout_);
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

  if (NumElements() == 0) return;
  if (!layout_.IsNonOverlapping())
    throw std::invalid_argument(
        "CopyFrom cannot write an overlapping tensor view");
  if (buffer_ == src.buffer_) {
    if (StorageOffset() == src.StorageOffset() && Strides() == src.Strides())
      return;
    CopyFrom(*src.DenseCopy());
    return;
  }
  if (GetDevice() == src.GetDevice() &&
      (!IsContiguous() || !src.IsContiguous())) {
    core::DeviceGuard guard(GetDevice());
    const Dispatcher::KeyT key{GetDevice().type(), "StridedCopy"};
    if (Dispatcher::Instance().HasKernel(key)) {
      Dispatcher::Instance().Call<void>(key, src.Detach(), Detach());
      return;
    }

    // Backends without a strided kernel can still copy through their runtime.
    // Merge a suffix only when both layouts address it contiguously. Broadcast
    // axes remain separate runs; device pointers are never dereferenced here.
    size_t run_elements = 1;
    for (size_t dim = Dims().size(); dim-- > 0;) {
      const auto size = static_cast<size_t>(Dims()[dim]);
      if (size == 1) continue;
      if (static_cast<size_t>(Strides()[dim]) != run_elements ||
          static_cast<size_t>(src.Strides()[dim]) != run_elements)
        break;
      run_elements *= size;
    }
    const auto item_size = kDataTypeToSize.at(Dtype());
    auto *output = static_cast<char *>(DataPtr());
    const auto *input = static_cast<const char *>(src.DataPtr());
    auto *impl = core::GetDeviceGuardImpl(GetDevice().type());
    auto *stream = impl->GetStream(GetDevice());
    BumpVersion();
    for (size_t i = 0; i < NumElements(); i += run_elements) {
      const auto dst_offset = layout_.StorageIndex(i) - StorageOffset();
      const auto src_offset = src.layout_.StorageIndex(i) - src.StorageOffset();
      impl->MemcpyAsync(
          output + dst_offset * item_size, input + src_offset * item_size,
          run_elements * item_size, core::MemcpyKind::kD2D, stream);
    }
    return;
  }
  if (!IsContiguous() || !src.IsContiguous()) {
    auto packed = src.DenseCopy();
    if (src.GetDevice() != GetDevice())
      packed = std::make_shared<Tensor>(packed->To(GetDevice()));
    CopyFrom(*packed);
    return;
  }

  const size_t nbytes = SizeInBytes();
  BumpVersion();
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
    // TODO(dcj): maybe support p2p api later
    // P2P
    //  1. D2H
    Tensor cpu_tensor(Dims(), dtype_, Device());
    cpu_tensor.CopyFrom(src);
    //  2. H2D
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), cpu_tensor.DataPtr(), nbytes,
                      core::MemcpyKind::kH2D, impl->GetStream(dst_dev));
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
  if (dim < 0) dim += Dims().size();
  if (split_size <= 0 || dim < 0 || dim >= Dims().size())
    throw std::invalid_argument("Invalid Split size or dimension");
  std::vector<std::shared_ptr<Tensor>> outputs;
  if (Dims()[dim] == 0) return {Narrow(dim, 0, 0)};
  for (int64_t start = 0; start < Dims()[dim];) {
    const auto length = std::min<int64_t>(split_size, Dims()[dim] - start);
    outputs.push_back(Narrow(dim, start, length));
    start += length;
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks,
                                                   int64_t dim) {
  if (dim < 0) dim += Dims().size();
  if (chunks <= 0 || dim < 0 || dim >= Dims().size())
    throw std::invalid_argument("Invalid Chunk count or dimension");
  const int64_t size = Dims()[dim];
  if (size == 0) {
    std::vector<std::shared_ptr<Tensor>> result;
    for (int64_t i = 0; i < chunks; ++i) result.push_back(Narrow(dim, 0, 0));
    return result;
  }
  const int64_t width = size / chunks + (size % chunks != 0);
  std::vector<std::shared_ptr<Tensor>> result;
  for (int64_t start = 0; start < size;) {
    const auto length = std::min(width, size - start);
    result.push_back(Narrow(dim, start, length));
    start += length;
  }
  return result;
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
    dim += Dims().size();
  }
  return std::make_shared<autograd::RepeatInterleave>(repeat, dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::NoOp>(dims)->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::DenseCopy() const {
  auto result = std::make_shared<Tensor>(Dims(), Dtype(), GetDevice());
  result->CopyFrom(*this);
  result->sequence_parallel_ = sequence_parallel_;
  result->is_expert_parallel_ = is_expert_parallel_;
  return result;
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  try {
    layout_.View(dims);
  } catch (const std::invalid_argument &) {
    return Contiguous()->View(dims);
  }
  return View(dims);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  if (dim < 0) dim += Dims().size();
  if (dim < 0 || dim >= Dims().size())
    throw std::out_of_range("Invalid Narrow dimension");
  if (start < 0) start += Dims()[dim];
  if (start < 0 || length < 0 || start > Dims()[dim] ||
      length > Dims()[dim] - start)
    throw std::out_of_range("Narrow range outside tensor shape");
  return Slice(dim, start, start + length);
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  if (dims.size() != Dims().size())
    throw std::invalid_argument("Permute rank mismatch");
  std::vector<int64_t> order(dims.size());
  std::iota(order.begin(), order.end(), 0);
  auto requested = dims;
  std::vector<bool> seen(dims.size(), false);
  for (auto &dim : requested) {
    if (dim < 0) dim += dims.size();
    if (dim < 0 || dim >= dims.size() || seen[dim])
      throw std::invalid_argument("Invalid Permute dimensions");
    seen[dim] = true;
  }
  auto result = shared_from_this();
  for (size_t i = 0; i < order.size(); ++i) {
    auto found = std::find(order.begin() + i, order.end(), requested[i]);
    const auto j = found - order.begin();
    if (i != j) {
      result = result->Transpose(i, j);
      std::swap(order[i], order[j]);
    }
  }
  return result.get() == this ? View(Dims()) : result;
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Expand>(dims)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) return shared_from_this();
  return std::make_shared<autograd::Contiguous>()->Apply(
      {shared_from_this()})[0];
}

bool Tensor::IsContiguous() const { return layout_.IsContiguous(); }

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  auto ndim = Dims().size();
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim <= ndim);

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(Dims()[i]);
    } else {
      flatten_size *= Dims()[i];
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
  if (dim < 0) {
    dim += Dims().size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, Dims().size());

  std::vector<int64_t> new_shape = Dims();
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
  // Slice only on one dimension
  if (dim < 0) {
    dim += Dims().size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, Dims().size());
  std::vector<int64_t> starts(Dims().size(), 0);
  std::vector<int64_t> ends = Dims();
  std::vector<int64_t> steps(Dims().size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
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
      CHECK_EQ(Dims().size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype_, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(Dims().size(), gradient->Dims().size());
      for (int idx = 0; idx < Dims().size(); ++idx) {
        CHECK_EQ(Dims()[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->PrepareForBackward(output_idx_);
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

  Tensor cpu_tensor(Dims(), dtype_, Device());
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
  for (size_t i = 0; i < Dims().size(); ++i) {
    header_ss << Dims()[i];
    if (i != Dims().size() - 1) {
      header_ss << ", ";
    }
  }
  if (Dims().size() == 1) {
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

  Tensor cpu_tensor(Dims(), dtype_, Device());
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

  const int ndim = Dims().size();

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
      step *= Dims()[d];
    }
    int n = Dims()[dim];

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
  for (size_t i = 0; i < Dims().size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << Dims()[i];
  }
  if (Dims().size() == 1) {
    os << ",";
  }
  os << "))\n";
}
}  // namespace infini_train
