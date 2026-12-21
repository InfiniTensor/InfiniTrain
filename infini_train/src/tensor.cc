#include "infini_train/include/tensor.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/init.h"

#include "infini_train/src/autograd/layout_view.h"
#include "infini_train/src/tensor_internal.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train {
namespace {
std::atomic<uint64_t> storage_allocations{0};
}  // namespace

uint64_t TensorBuffer::AllocationCount() { return storage_allocations.load(); }

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  core::DeviceGuard guard(device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  impl->MallocAsync(&data_, size, impl->GetStream(device));
  ++storage_allocations;
}

TensorBuffer::~TensorBuffer() {
  core::DeviceGuard guard(device_);
  auto* impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void* TensorBuffer::DataPtr() { return data_; }

const void* TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t>& dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims), dtype_(dtype), requires_grad_(requires_grad) {
  num_elements_ = layout::Numel(dims);
  strides_ = layout::ContiguousStrides(dims);
  if (num_elements_ >
      std::numeric_limits<size_t>::max() / kDataTypeToSize.at(dtype))
    throw std::overflow_error("Tensor byte size overflow");
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);
  version_ = buffer_->version_;
}

Tensor::Tensor(const std::vector<int64_t>& dims, DataType dtype)
    : Tensor(dims, dtype, Device()) {}

Tensor::Tensor(const Tensor& tensor, size_t byte_offset,
               const std::vector<int64_t>& dims)
    : buffer_(tensor.buffer_),
      version_(tensor.version_),
      dims_(dims),
      dtype_(tensor.dtype_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  if (!buffer_) {
    throw std::runtime_error("Tensor has no storage");
  }
  sequence_parallel_ = tensor.sequence_parallel_;
  if (byte_offset == 0 && dims == tensor.dims_) {
    num_elements_ = tensor.num_elements_;
    strides_ = tensor.strides_;
    contiguous_ = tensor.contiguous_;
    // A metadata-only copy (including Detach) preserves an empty view's
    // logical offset. No new range of bytes becomes accessible.
    byte_offset_ = tensor.byte_offset_;
    return;
  }
  if (!tensor.IsContiguous()) {
    throw std::invalid_argument(
        "Byte-offset constructor requires contiguous source");
  }
  num_elements_ = layout::Numel(dims);
  strides_ = layout::ContiguousStrides(dims);
  const auto capacity = buffer_->Size();
  if (byte_offset % kDataTypeToSize.at(dtype_) ||
      tensor.byte_offset_ > capacity ||
      byte_offset > capacity - tensor.byte_offset_ ||
      SizeInBytes() > capacity - tensor.byte_offset_ - byte_offset)
    throw std::out_of_range(
        "Byte-offset tensor exceeds storage or is misaligned");
  if (tensor.version_ != tensor.buffer_->version_) {
    const size_t domain_bytes = tensor.SizeInBytes();
    if (byte_offset > domain_bytes ||
        SizeInBytes() > domain_bytes - byte_offset) {
      throw std::out_of_range("Byte-offset tensor exceeds version domain");
    }
  }
  byte_offset_ = tensor.byte_offset_ + byte_offset;
}

Tensor::Tensor(const float* data, const std::vector<int64_t>& dims,
               DataType dtype, Device device)
    : dims_(dims), num_elements_(layout::Numel(dims)), dtype_(dtype) {
  strides_ = layout::ContiguousStrides(dims);
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  if (num_elements_ >
      std::numeric_limits<size_t>::max() / kDataTypeToSize.at(dtype))
    throw std::overflow_error("Tensor byte size overflow");
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype) * num_elements_);
  version_ = buffer_->version_;

  if (!num_elements_) return;
  if (!data) throw std::invalid_argument("Null data for a nonempty tensor");
  core::DeviceGuard guard(device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  if (device.type() == Device::DeviceType::kCPU) {
    impl->MemcpyAsync(buffer_->DataPtr(), data, buffer_->Size(),
                      core::MemcpyKind::kD2D, impl->GetStream(device));
  } else {
    detail::CopyFromHost(impl, device, buffer_->DataPtr(), data,
                         buffer_->Size());
  }
}

Tensor::Tensor(const float* data, const std::vector<int64_t>& dims,
               DataType dtype)
    : Tensor(data, dims, dtype, Device()) {}

void Tensor::SetData(const Tensor& tensor, size_t byte_offset,
                     bool preserve_data) {
  if (!buffer_ || !tensor.buffer_)
    throw std::runtime_error("Tensor has no storage");
  if (!IsContiguous() || !tensor.IsContiguous()) {
    throw std::invalid_argument("SetData requires contiguous storage");
  }
  if (tensor.GetDevice() != GetDevice() || tensor.Dtype() != Dtype()) {
    throw std::invalid_argument("SetData requires matching device and dtype");
  }
  const auto capacity = tensor.buffer_->Size();
  if (byte_offset % kDataTypeToSize.at(dtype_) ||
      tensor.byte_offset_ > capacity ||
      byte_offset > capacity - tensor.byte_offset_ ||
      SizeInBytes() > capacity - tensor.byte_offset_ - byte_offset)
    throw std::out_of_range("SetData exceeds storage or is misaligned");
  if (tensor.version_ != tensor.buffer_->version_) {
    const size_t domain_bytes = tensor.SizeInBytes();
    if (byte_offset > domain_bytes ||
        SizeInBytes() > domain_bytes - byte_offset) {
      throw std::out_of_range("SetData exceeds version domain");
    }
  }

  if (preserve_data && num_elements_) {
    Tensor destination(tensor, byte_offset, dims_);
    detail::CopyContiguousSameDevice(destination, *this);
    destination.BumpVersion();
  }

  buffer_ = tensor.buffer_;
  version_ = tensor.version_;
  byte_offset_ = tensor.byte_offset_ + byte_offset;
  if (grad_fn_) grad_fn_->MarkOutputRebound(output_idx_);
}

Device Tensor::GetDevice() const {
  if (!buffer_) throw std::runtime_error("Tensor has no storage");
  return buffer_->GetDevice();
}

void* Tensor::DataPtr() {
  if (!num_elements_) return nullptr;
  if (!byte_offset_) return buffer_->DataPtr();
  return static_cast<uint8_t*>(buffer_->DataPtr()) + byte_offset_;
}

const void* Tensor::DataPtr() const {
  if (!num_elements_) return nullptr;
  if (!byte_offset_) return buffer_->DataPtr();
  return static_cast<const uint8_t*>(buffer_->DataPtr()) + byte_offset_;
}

size_t Tensor::SizeInBytes() const {
  if (num_elements_ >
      std::numeric_limits<size_t>::max() / kDataTypeToSize.at(dtype_))
    throw std::overflow_error("Tensor logical byte size overflow");
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

const std::vector<int64_t>& Tensor::Dims() const { return dims_; }

size_t Tensor::NumElements() const { return num_elements_; }

DataType Tensor::Dtype() const { return dtype_; }

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(*this, 0, dims_);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  if (!GetDevice().IsCPU() || dtype_ != DataType::kFLOAT32 || dims_.empty() ||
      !IsContiguous()) {
    throw std::invalid_argument(
        "EigenMatrix requires a contiguous non-scalar FP32 CPU tensor");
  }
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(),
                                     int64_t{1}, std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float*>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  if (!GetDevice().IsCPU() || dtype_ != DataType::kFLOAT32 ||
      dims_.size() != 1 || !IsContiguous()) {
    throw std::invalid_argument(
        "EigenVector requires a contiguous 1D FP32 CPU tensor");
  }
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float*>(DataPtr()), 1, dims_[0]);
}

// operator overloading
std::shared_ptr<Tensor> Tensor::Equals(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Equals>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Equals(float scalar) {
  return std::make_shared<autograd::EqualsScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Lt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(float scalar) {
  return std::make_shared<autograd::LtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Gt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(float scalar) {
  return std::make_shared<autograd::GtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Le(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Le>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Le(float scalar) {
  return std::make_shared<autograd::LeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Ge>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(float scalar) {
  return std::make_shared<autograd::GeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::And(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::And>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Or(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Or>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Add>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(float scalar) {
  return std::make_shared<autograd::AddScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sub(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Sub>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Mul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(float scalar) {
  return std::make_shared<autograd::MulScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Div(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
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

std::shared_ptr<Tensor> Tensor::Gather(int dim,
                                       const std::shared_ptr<Tensor>& index) {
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

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  const auto ndim = dims_.size();
  const auto start_dim = layout::NormalizeDim(start, std::max<size_t>(ndim, 1));
  const auto end_dim = layout::NormalizeDim(end, std::max<size_t>(ndim, 1));
  if (start_dim > end_dim)
    throw std::invalid_argument("Flatten dimensions are reversed");
  if (!ndim) return Reshape({1});
  if (start_dim == end_dim) {
    const auto logical = NumElements() ? layout::ContiguousStrides(dims_)
                                       : std::vector<int64_t>(ndim, 0);
    return autograd::ApplyView(shared_from_this(), dims_, strides_, {},
                               logical);
  }

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(dims_[i]);
    } else {
      if (__builtin_mul_overflow(flatten_size, dims_[i], &flatten_size))
        throw std::overflow_error("Tensor shape overflow");
      if (i == end_dim) {
        new_shape.push_back(flatten_size);
      }
    }
  }

  return Reshape(new_shape);
}

std::shared_ptr<Tensor> Tensor::MaskedFill(const std::shared_ptr<Tensor>& mask,
                                           float value) {
  CHECK(mask && GetDevice() == mask->GetDevice());
  return std::make_shared<autograd::Mask>(mask, value)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Matmul(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
  return std::make_shared<autograd::Matmul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Outer(const std::shared_ptr<Tensor>& other) {
  CHECK(other && GetDevice() == other->GetDevice());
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

std::shared_ptr<Tensor> Tensor::grad() const { return grad_; }
void Tensor::set_grad(const std::shared_ptr<Tensor>& grad) {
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

bool Tensor::HasGradOverwriteFlag() const { return grad_overwrite_once_; }

bool Tensor::ConsumeGradOverwriteFlag() {
  bool flag = grad_overwrite_once_;
  grad_overwrite_once_ = false;
  return flag;
}

void Tensor::Backward(std::shared_ptr<Tensor> gradient, bool retain_graph,
                      bool create_graph) const {
  CHECK(!retain_graph && !create_graph) << "Not implemented yet!";
  if (grad_fn_ && grad_fn_->HasReboundOutput(output_idx_))
    throw std::runtime_error(autograd::Function::kOutputRebound);
  std::shared_ptr<autograd::Function> root = grad_fn_;
  if (!root && requires_grad_)
    root =
        std::const_pointer_cast<Tensor>(shared_from_this())->grad_accumulator();
  if (root) {
    if (!gradient) {
      CHECK_EQ(dims_.size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype_, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK(GetDevice() == gradient->GetDevice());
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
      }
    }
    root->PrepareBackward();
    // A leaf accumulator has one slot, independently of the output index of
    // the operation that originally produced a non-differentiable tensor.
    root->BackwardPartial(gradient, grad_fn_ ? output_idx_ : 0);
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment

  if (!grad_accumulator_) {
    grad_accumulator_ =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  }
  return grad_accumulator_;
}

void Tensor::ResetAccumulator(const autograd::AccumulateGrad* expected) {
  if (!expected || grad_accumulator_.get() == expected) {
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

autograd::PreAccumulateGradHook* Tensor::pre_accumulate_grad_hook() const {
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

autograd::PostAccumulateGradHook* Tensor::post_accumulate_grad_hook() const {
  return post_accumulate_grad_hook_.get();
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  return a->Equals(b);
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor>& t,
                                   float scalar) {
  return t->Equals(scalar);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  return a->Lt(b);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor>& a,
                                  float scalar) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<(float scalar,
                                  const std::shared_ptr<Tensor>& a) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  return a->Gt(b);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor>& a,
                                  float scalar) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(float scalar,
                                  const std::shared_ptr<Tensor>& a) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  return a->Le(b);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor>& a,
                                   float scalar) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator<=(float scalar,
                                   const std::shared_ptr<Tensor>& a) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  return a->Ge(b);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor>& a,
                                   float scalar) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(float scalar,
                                   const std::shared_ptr<Tensor>& a) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator&(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  return a->And(b);
}

std::shared_ptr<Tensor> operator|(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  return a->Or(b);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& t1,
                                  const std::shared_ptr<Tensor>& t2) {
  return t1->Add(t2);
}

std::shared_ptr<Tensor> operator+(float scalar,
                                  const std::shared_ptr<Tensor>& t) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& t,
                                  float scalar) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& t1,
                                  const std::shared_ptr<Tensor>& t2) {
  return t1->Sub(t2);
}

std::shared_ptr<Tensor> operator-(float scalar,
                                  const std::shared_ptr<Tensor>& t) {
  return t->Neg()->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& t,
                                  float scalar) {
  return t->Add(-scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& t) {
  return t->Neg();
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& t1,
                                  const std::shared_ptr<Tensor>& t2) {
  return t1->Mul(t2);
}

std::shared_ptr<Tensor> operator*(float scalar,
                                  const std::shared_ptr<Tensor>& t) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& t,
                                  float scalar) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor>& t1,
                                  const std::shared_ptr<Tensor>& t2) {
  return t1->Div(t2);
}

std::shared_ptr<Tensor> operator/(float scalar,
                                  const std::shared_ptr<Tensor>& t) {
  return t->Reciprocal()->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor>& t,
                                  float scalar) {
  return t->Mul(1.0f / scalar);
}

void Tensor::SaveAsNpy(const std::string& path) const {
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
  file.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
  file.write(header.c_str(), header.size());

  // Write data
  file.write(reinterpret_cast<const char*>(cpu_tensor.DataPtr()), num_bytes);

  file.close();
}

}  // namespace infini_train
