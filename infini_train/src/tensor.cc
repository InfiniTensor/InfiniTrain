#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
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
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  if (!GetDevice().IsCPU() || dtype_ != DataType::kFLOAT32 || dims_.empty()) {
    throw std::invalid_argument(
        "EigenMatrix requires a non-scalar CPU FP32 tensor");
  }
  // InitLayout already checked the product, including zero-width rows.
  int64_t bs = 1;
  for (size_t i = 0; i + 1 < dims_.size(); ++i) bs *= dims_[i];
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  if (!GetDevice().IsCPU() || dtype_ != DataType::kFLOAT32 ||
      dims_.size() != 1) {
    throw std::invalid_argument("EigenVector requires a CPU FP32 vector");
  }
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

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

std::vector<std::shared_ptr<Tensor>> Tensor::Split(int64_t split_size,
                                                   int64_t dim) {
  return std::make_shared<autograd::Split>(split_size, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &lengths, int64_t dim) {
  return std::make_shared<autograd::Split>(lengths, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    std::initializer_list<int64_t> lengths, int64_t dim) {
  return Split(std::vector<int64_t>(lengths), dim);
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks,
                                                   int64_t dim) {
  if (!CurrentLayoutOptions().shared_views)
    throw std::logic_error("Chunk requires shared views");
  if (chunks <= 0) throw std::invalid_argument("Chunk count must be positive");
  const auto n = dims_[NormalizeAxis(dim)];
  if (n) return Split(1 + (n - 1) / chunks, dim);
  if (chunks > INT32_MAX) throw std::overflow_error("too many Chunk outputs");
  return Split(std::vector<int64_t>(chunks, 0), dim);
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
  return std::make_shared<autograd::NoOp>(dims)->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::NoOp>(dims, /*allow_copy=*/true)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  if (dims_.empty()) {
    if (start < -1 || start > 0 || end < -1 || end > 0)
      throw std::out_of_range("scalar Flatten axis out of range");
    return Reshape({1});
  }
  start = NormalizeAxis(start);
  end = NormalizeAxis(end);
  if (end < start) throw std::invalid_argument("reversed Flatten interval");
  // InitLayout checked the product of all nonzero dimensions.
  auto shape = dims_;
  for (auto i = start + 1; i <= end; ++i) shape[start] *= shape[i];
  shape.erase(shape.begin() + start + 1, shape.begin() + end + 1);
  return Reshape(shape);
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  return std::make_shared<autograd::Slice>(starts, ends, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  dim = NormalizeAxis(dim);
  std::vector<int64_t> starts(dims_.size(), 0);
  std::vector<int64_t> ends = dims_;
  std::vector<int64_t> steps(dims_.size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

int64_t Tensor::NormalizeAxis(int64_t dim) const {
  const auto rank = static_cast<int64_t>(dims_.size());
  if (dim < -rank || dim >= rank)
    throw std::out_of_range("tensor axis out of range");
  return dim < 0 ? dim + rank : dim;
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  if (!CurrentLayoutOptions().shared_views)
    throw std::logic_error("Narrow requires shared views");
  dim = NormalizeAxis(dim);
  const auto size = dims_[dim];
  if (start < 0) start += size;
  if (start < 0 || start > size || length < 0 || length > size - start)
    throw std::invalid_argument("invalid Narrow start or length");
  // Unlike Slice, Narrow must never fall back to a copy.
  CheckViewLayout();
  return Slice(dim, start, start + length);
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Permute>(dims)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Transpose(int64_t dim0, int64_t dim1) {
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
void Tensor::CheckGradBinding(const Tensor &grad) const {
  if (grad.GetDevice() != GetDevice() || grad.Dtype() != Dtype() ||
      grad.Dims() != Dims())
    throw std::invalid_argument("gradient shape, dtype or device mismatch");
  if (grad.overlapping_) throw std::logic_error("overlapping gradient target");
  if (!SharesStorageWith(grad) || !NumElements()) return;
  // InitLayout already validated these non-negative spans.
  const auto last = [](const Tensor &t) {
    int64_t index = t.storage_offset_;
    for (size_t i = 0; i < t.dims_.size(); ++i)
      index += (t.dims_[i] - 1) * t.strides_[i];
    return index;
  };
  if (last(*this) >= grad.storage_offset_ && last(grad) >= storage_offset_)
    throw std::logic_error("gradient may overlap its parameter");
}

void Tensor::set_grad(const std::shared_ptr<Tensor> &grad) {
  if (grad) CheckGradBinding(*grad);
  grad_ = grad;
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
  if (copied_leaf_ || !requires_grad_) {
    throw std::logic_error(
        "Backward requires an original differentiable tensor");
  }
  if (!gradient) {
    if (!dims_.empty())
      throw std::invalid_argument("non-scalar Backward requires a seed");
    gradient = std::make_shared<Tensor>(dims_, dtype_, GetDevice());
    gradient->Fill(1.0);
  } else if (gradient->GetDevice() != GetDevice() ||
             gradient->Dtype() != dtype_ || gradient->Dims() != dims_) {
    throw std::invalid_argument(
        "Backward seed shape, device or dtype mismatch");
  }
  if (grad_fn_) {
    grad_fn_->RunBackward(gradient, output_idx_);
  } else {
    // Contiguous() is an identity on a leaf. It has no synthetic NoOp edge.
    auto self = std::const_pointer_cast<Tensor>(shared_from_this());
    auto accumulator = std::make_shared<autograd::AccumulateGrad>(self);
    if (CurrentLayoutOptions().shared_views) {
      // Validate the original seed against the destination before copying.
      accumulator->RunBackward(gradient, 0);
    } else {
      accumulator->BackwardPartial(gradient->CopyLogical(true), 0);
    }
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  if (copied_leaf_) {
    throw std::logic_error("detach a copied leaf before enabling gradients");
  }
  auto accumulator = grad_accumulator_.lock();
  if (!accumulator) {
    accumulator =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
    grad_accumulator_ = accumulator;
  }
  return accumulator;
}

void Tensor::ResetAccumulator() {
  // An independent leaf-root backward must not unbind a pending graph edge.
  // The weak cache expires automatically when the graph releases that edge.
  if (grad_accumulator_.expired()) grad_accumulator_.reset();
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
