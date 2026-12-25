#include "infini_train/include/layout.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
using Shape = TensorLayout::Shape;
using Ptr = TensorLayout::Ptr;
thread_local bool record = false;
thread_local bool force = false;
thread_local std::vector<StrideEvent> events;

int64_t Product(int64_t a, int64_t b) {
  CHECK_GE(a, 0);
  CHECK_GE(b, 0);
  CHECK(a == 0 || b <= std::numeric_limits<int64_t>::max() / a)
      << "Layout overflow";
  return a * b;
}
}  // namespace

void StrideFeedback::Enable(bool enabled) { record = enabled; }
void StrideFeedback::ForceDense(bool enabled) { force = enabled; }
bool StrideFeedback::DenseRequired() { return force; }
void StrideFeedback::Record(const std::string &op, const Tensor &t, bool copied,
                            const char *reason) {
  static const bool trace = std::getenv("INFINITRAIN_STRIDE_TRACE") != nullptr;
  if (trace)
    std::clog << "stride " << op << " " << copied << " " << reason
              << " rank=" << t.Dims().size() << " offset=" << t.StorageOffset()
              << "\n";
  if (record)
    events.push_back({op, reason, copied, t.Dims(), t.Strides(),
                      static_cast<int64_t>(t.StorageOffset())});
}
std::vector<StrideEvent> StrideFeedback::Drain() {
  return std::exchange(events, {});
}

int64_t TensorLayout::Count(const Shape &dims) {
  int64_t n = 1;
  for (auto d : dims) n = Product(n, d);
  return n;
}
Shape TensorLayout::Dense(const Shape &dims) {
  Shape result(dims.size());
  int64_t s = 1;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    result[i] = s;
    s = Product(s, std::max<int64_t>(dims[i], 1));
  }
  return result;
}
int64_t TensorLayout::Axis(int64_t dim, int64_t rank) {
  if (dim < 0) dim += rank;
  CHECK_GE(dim, 0);
  CHECK_LT(dim, rank);
  return dim;
}
Shape TensorLayout::Infer(Shape dims, int64_t count) {
  int64_t missing = -1;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == -1) {
      CHECK_EQ(missing, -1) << "Only one inferred dimension is allowed";
      missing = i;
      dims[i] = 1;
    }
  }
  auto known = Count(dims);
  if (missing >= 0) {
    CHECK_GT(known, 0) << "Ambiguous inferred dimension";
    CHECK_EQ(count % known, 0);
    dims[missing] = count / known;
  } else {
    CHECK_EQ(known, count) << "View element count mismatch";
  }
  return dims;
}

const Shape &Tensor::Strides() const { return strides_; }
size_t Tensor::StorageOffset() const {
  return offset_ / kDataTypeToSize.at(dtype_);
}
bool Tensor::SharesStorage(const Tensor &other) const {
  return buffer_ && buffer_ == other.buffer_;
}
bool Tensor::IsContiguous() const {
  if (!num_elements_) return true;
  int64_t expected = 1;
  for (int i = static_cast<int>(dims_.size()) - 1; i >= 0; --i) {
    if (dims_[i] > 1 && strides_[i] != expected) return false;
    expected *= dims_[i];
  }
  return true;
}

// Flatten leading batch dimensions only if successive matrices are equally
// spaced.
std::optional<MatrixLayout> Tensor::GemmLayout() const {
  int rank = dims_.size();
  if (rank < 2 || !num_elements_) return std::nullopt;
  if (IsContiguous()) {
    int64_t k = dims_.back();
    if (k > std::numeric_limits<int>::max()) return std::nullopt;
    int64_t span = k * dims_[rank - 2];
    return MatrixLayout{false, static_cast<int>(k),
                        num_elements_ > static_cast<size_t>(span) ? span : 0};
  }
  auto row = strides_[rank - 2], col = strides_.back();
  bool tr = col != 1 || row < dims_.back();
  if (tr && (row != 1 || col < dims_[rank - 2])) return std::nullopt;
  auto ld = tr ? col : row;
  if (ld > std::numeric_limits<int>::max()) return std::nullopt;
  int64_t batch = 0, count = 1;
  for (int i = rank - 3; i >= 0; --i) {
    if (dims_[i] == 1) continue;
    if (count == 1) batch = strides_[i];
    if (!batch || strides_[i] / count != batch || strides_[i] % count)
      return std::nullopt;
    count *= dims_[i];
  }
  return MatrixLayout{tr, static_cast<int>(ld), batch};
}

Ptr TensorLayout::Alias(const Tensor &t, Shape dims, Shape strides,
                        int64_t offset) {
  CHECK_EQ(dims.size(), strides.size());
  auto n = Count(dims);
  CHECK_LE(static_cast<size_t>(n),
           std::numeric_limits<size_t>::max() / kDataTypeToSize.at(t.dtype_));
  const auto width = kDataTypeToSize.at(t.dtype_);
  auto capacity = (t.buffer_->Size() - t.offset_) / width;
  CHECK_GE(offset, 0);
  CHECK_LE(static_cast<size_t>(offset), capacity);
  if (n) {
    auto remaining = capacity - offset;
    CHECK_GT(remaining, 0u);
    for (size_t i = 0; i < dims.size(); ++i) {
      auto span = Product(dims[i] - 1, strides[i]);
      CHECK_LT(static_cast<size_t>(span), remaining) << "View exceeds storage";
      remaining -= span;
    }
  }
  auto out = std::make_shared<Tensor>();
  out->buffer_ = t.buffer_;
  out->offset_ = t.offset_ + offset * width;
  out->dims_ = std::move(dims);
  out->strides_ = std::move(strides);
  out->num_elements_ = n;
  out->dtype_ = t.dtype_;
  out->sequence_parallel_ = t.sequence_parallel_;
  out->is_expert_parallel_ = t.is_expert_parallel_;
  return out;
}

// Read dimensions from the right. Each run with constant physical step
// can be refactored independently. Never merge across a gap or permutation.
std::optional<Shape> TensorLayout::ViewStrides(const Tensor &t,
                                               const Shape &dims) {
  if (t.Dims() == dims) return t.Strides();
  if (t.IsContiguous()) return Dense(dims);
  Shape result(dims.size());
  int j = static_cast<int>(dims.size()) - 1;
  int i = static_cast<int>(t.Dims().size()) - 1;
  while (i >= 0) {
    if (t.Dims()[i] == 1) {
      --i;
      continue;
    }
    int64_t unit = t.Strides()[i], run = t.Dims()[i];
    --i;
    while (i >= 0 &&
           (t.Dims()[i] == 1 || t.Strides()[i] == Product(run, unit))) {
      run *= t.Dims()[i--];
    }
    int64_t used = 1;
    while (j >= 0 && (used < run || dims[j] == 1)) {
      result[j] = Product(used, unit);
      used *= dims[j--];
    }
    if (used != run) return std::nullopt;
  }
  if (j >= 0) return std::nullopt;
  return result;
}
Ptr TensorLayout::View(const Tensor &t, const Shape &dims) {
  auto shape = Infer(dims, t.NumElements());
  auto strides = ViewStrides(t, shape);
  CHECK(strides.has_value())
      << "View incompatible with strides; use Reshape or Contiguous";
  return Alias(t, shape, *strides);
}
Ptr TensorLayout::Permute(const Tensor &t, Shape order) {
  auto rank = t.Dims().size();
  CHECK_EQ(rank, order.size());
  Shape dims(rank), strides(rank);
  std::vector<bool> seen(rank);
  for (size_t i = 0; i < rank; ++i) {
    auto axis = Axis(order[i], rank);
    CHECK(!seen[axis]) << "Duplicate axis";
    seen[axis] = true;
    dims[i] = t.Dims()[axis];
    strides[i] = t.Strides()[axis];
  }
  return Alias(t, dims, strides);
}
Ptr TensorLayout::Transpose(const Tensor &t, int64_t a, int64_t b) {
  Shape order(t.Dims().size());
  std::iota(order.begin(), order.end(), 0);
  std::swap(order[Axis(a, order.size())], order[Axis(b, order.size())]);
  return Permute(t, order);
}
Ptr TensorLayout::Slice(const Tensor &t, Shape starts, Shape ends,
                        const Shape &steps) {
  Shape dims = t.Dims(), strides = t.Strides();
  CHECK_EQ(dims.size(), starts.size());
  CHECK_EQ(dims.size(), ends.size());
  CHECK_EQ(dims.size(), steps.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GT(steps[i], 0) << "Slice requires positive steps";
    auto bound = [n = dims[i]](int64_t x) {
      return std::clamp<int64_t>(x < 0 ? x + n : x, 0, n);
    };
    starts[i] = bound(starts[i]);
    ends[i] = bound(ends[i]);
    dims[i] =
        ends[i] <= starts[i] ? 0 : 1 + (ends[i] - 1 - starts[i]) / steps[i];
    strides[i] = Product(strides[i], steps[i]);
  }
  int64_t offset = 0;
  if (Count(dims))
    for (size_t i = 0; i < dims.size(); ++i)
      offset += starts[i] * t.Strides()[i];
  return Alias(t, dims, strides, offset);
}
Ptr TensorLayout::Expand(const Tensor &t, Shape dims) {
  CHECK_GE(dims.size(), t.Dims().size());
  Shape strides(dims.size(), 0);
  int pad = dims.size() - t.Dims().size();
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    int64_t n = i < pad ? 1 : t.Dims()[i - pad];
    if (dims[i] == -1 && i >= pad) dims[i] = n;
    CHECK_GE(dims[i], 0);
    CHECK(n == 1 || n == dims[i]) << "Expand requires a singleton dimension";
    if (n == dims[i]) {
      if (i >= pad)
        strides[i] = t.Strides()[i - pad];
      else if (i + 1 < static_cast<int>(dims.size()))
        strides[i] = Product(dims[i + 1], strides[i + 1]);
    }
  }
  return Alias(t, dims, strides);
}
void TensorLayout::MarkWrite(Tensor &t) { t.buffer_->BumpVersion(); }
Ptr TensorLayout::Materialize(const Tensor &t) {
  auto out = std::make_shared<Tensor>(t.Dims(), t.Dtype(), t.GetDevice());
  out->CopyFrom(t);
  out->sequence_parallel_ = t.sequence_parallel_;
  out->is_expert_parallel_ = t.is_expert_parallel_;
  return out;
}
Ptr TensorLayout::Prepare(const Ptr &t, const std::string &op, size_t index) {
  if (!t) return nullptr;
  if (op == "SliceFunction" || op == "TransposeFunction" ||
      op == "NoOpFunction" || op == "PermuteFunction" ||
      op == "ExpandFunction" || op == "SplitFunction" ||
      op == "LayoutCopyFunction") {
    StrideFeedback::Record(op, *t, false, "layout operation");
    return t;
  }
  if (t->IsContiguous()) return t;
  const bool cuda = t->GetDevice().type() == Device::DeviceType::kCUDA;
  const bool gemm =
      cuda &&
      (op == "MatmulFunction" ||
       (op == "LinearFunction" && index < 2 && t->Dims().size() == 2)) &&
      t->GemmLayout().has_value();
  const bool elementwise =
      cuda && t->Dims().size() <= 8 &&
      (op == "Cast" || op == "AddFunction" || op == "SubFunction" ||
       op == "MulFunction" || op == "DivFunction" ||
       op == "AddScalarFunction" || op == "MulScalarFunction" ||
       op == "NegFunction" || op == "SinFunction" || op == "CosFunction" ||
       op == "TanhFunction" || op == "PowFunction" || op == "ExpFunction" ||
       op == "LogFunction" || op == "ReciprocalFunction" ||
       op == "RsqrtFunction");
  if (!force && cuda && t->Dims().size() <= 8 &&
      op == "RepeatInterleaveFunction") {
    StrideFeedback::Record(op, *t, false, "strided repeat");
    return t;
  }
  if (!force && (gemm || elementwise)) {
    StrideFeedback::Record(op, *t, false,
                           gemm ? "GEMM descriptor" : "strided elementwise");
    return t;
  }
  StrideFeedback::Record(
      op, *t, true, force ? "forced dense" : "kernel requires dense layout");
  return Materialize(*t);
}
}  // namespace infini_train
