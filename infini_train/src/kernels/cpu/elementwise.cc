#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/elementwise_layout.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;

template <typename T>
using Acc = std::conditional_t<(sizeof(T) < sizeof(float)), float, T>;

template <typename Func>
auto DispatchFloating(DataType dtype, Func func) {
  if (!IsFloatingPointDType(dtype))
    throw std::invalid_argument("unsupported CPU elementwise input type");
  return core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype, func, "CPU elementwise");
}

template <typename Func>
auto DispatchFloatingOrInt64(DataType dtype, Func func) {
  if (dtype == DataType::kINT64) return func.template operator()<int64_t>();
  return DispatchFloating(dtype, func);
}

template <typename T, typename Cmp>
int CompareScalar(T x, float scalar, Cmp cmp) {
  if constexpr (std::is_same_v<T, int64_t>) {
    return cmp(static_cast<double>(x), static_cast<double>(scalar)) ? 1 : 0;
  } else {
    return cmp(x, static_cast<T>(scalar)) ? 1 : 0;
  }
}

// Each source starts at its own storage offset. Only general layouts
// need the coordinate walk. Scalar and contiguous maps skip it entirely.
template <class T>
class Input {
 public:
  Input(const Tensor &tensor, const Shape &output)
      : read_(tensor),
        data_(static_cast<const T *>(read_.Data())),
        dims_(output) {
    if (!tensor.IsContiguous() || tensor.Dims() != output)
      strides_ = BroadcastStrides(tensor.Dims(), tensor.Strides(), output);
  }

  const T *Data() const { return data_; }
  Acc<T> operator[](size_t i) const {
    return static_cast<Acc<T>>(
        data_[strides_.empty() ? i : LayoutOffset(i, dims_, strides_)]);
  }

 private:
  LayoutRead read_;
  const T *data_;
  const Shape &dims_;
  Shape strides_;
};

template <class T, class Func>
Ptr UnaryForwardTyped(const Ptr &input, Func unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype());
  Input<T> x(*input, output->Dims());
  WriteOutput(*output, [&](void *ptr) {
    auto *dst = static_cast<T *>(ptr);
    const auto n = output->NumElements();
    if (input->IsContiguous()) {
      const auto *data = x.Data();
      for (size_t i = 0; i < n; ++i)
        dst[i] = static_cast<T>(unary_fn(static_cast<Acc<T>>(data[i])));
    } else {
      for (size_t i = 0; i < n; ++i) dst[i] = static_cast<T>(unary_fn(x[i]));
    }
  });
  return output;
}

template <class Func>
Ptr UnaryForward(const Ptr &input, Func unary_fn) {
  return DispatchFloating(input->Dtype(), [&]<typename T>() {
    return UnaryForwardTyped<T>(input, unary_fn);
  });
}

template <class Func>
Ptr UnaryForwardWithInt64(const Ptr &input, Func unary_fn) {
  return DispatchFloatingOrInt64(input->Dtype(), [&]<typename T>() {
    return UnaryForwardTyped<T>(input, unary_fn);
  });
}

template <class Func>
Ptr UnaryBackward(const Ptr &grad_output, const Ptr &a, Func unary_fn) {
  const auto dtype = grad_output->Dtype();
  if (a && a->Dtype() != dtype)
    throw std::invalid_argument("CPU unary gradient type mismatch");
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype);
  DispatchFloating(dtype, [&]<typename T>() {
    Input<T> dy(*grad_output, grad_output->Dims());
    std::optional<Input<T>> x;
    if (a) x.emplace(*a, grad_output->Dims());
    WriteOutput(*grad_input, [&](void *ptr) {
      auto *dst = static_cast<T *>(ptr);
      for (size_t i = 0; i < grad_input->NumElements(); ++i)
        dst[i] = static_cast<T>(dy[i] * unary_fn(x ? (*x)[i] : Acc<T>(0)));
    });
  });
  return grad_input;
}

template <class T, class Func>
Ptr BinaryForwardTyped(const Ptr &a, const Ptr &b, Func binary_fn) {
  if (a->Dtype() != b->Dtype())
    throw std::invalid_argument("CPU binary input type mismatch");
  const auto shape = BroadcastShape(a->Dims(), b->Dims());
  if (!CurrentLayoutOptions().shared_views && shape != a->Dims())
    throw std::invalid_argument(
        "legacy CPU binary requires right-side broadcast");
  auto output = std::make_shared<Tensor>(shape, a->Dtype());
  Input<T> x(*a, shape);
  Input<T> y(*b, shape);
  WriteOutput(*output, [&](void *ptr) {
    auto *dst = static_cast<T *>(ptr);
    const auto n = output->NumElements();
    if (a->Dims() == b->Dims() && a->IsContiguous() && b->IsContiguous()) {
      const auto *lhs = x.Data();
      const auto *rhs = y.Data();
      for (size_t i = 0; i < n; ++i)
        dst[i] = static_cast<T>(binary_fn(static_cast<Acc<T>>(lhs[i]),
                                          static_cast<Acc<T>>(rhs[i])));
    } else {
      for (size_t i = 0; i < n; ++i)
        dst[i] = static_cast<T>(binary_fn(x[i], y[i]));
    }
  });
  return output;
}

template <class Func>
Ptr BinaryForward(const Ptr &a, const Ptr &b, Func binary_fn) {
  return DispatchFloating(a->Dtype(), [&]<typename T>() {
    return BinaryForwardTyped<T>(a, b, binary_fn);
  });
}

template <class Func>
Ptr BinaryForwardWithInt64(const Ptr &a, const Ptr &b, Func binary_fn) {
  return DispatchFloatingOrInt64(a->Dtype(), [&]<typename T>() {
    return BinaryForwardTyped<T>(a, b, binary_fn);
  });
}

// Keep a widened accumulator only for low-precision broadcast reductions.
template <typename T>
class Gradient {
 public:
  Gradient(Tensor &target, const Shape &shape)
      : write_(target.BeginWrite()),
        data_(static_cast<T *>(write_.MutableDataPtr())),
        shape_(shape) {
    if (target.Dims() == shape) return;
    strides_ = BroadcastStrides(target.Dims(), target.Strides(), shape);
    if constexpr (sizeof(T) < sizeof(float))
      sums_.resize(target.NumElements());
    else if (target.NumElements())
      std::fill_n(data_, target.NumElements(), T(0));
  }

  void Add(size_t i, Acc<T> value) {
    if (strides_.empty()) {
      data_[i] = static_cast<T>(value);
      return;
    }
    const auto offset = LayoutOffset(i, shape_, strides_);
    if constexpr (sizeof(T) < sizeof(float))
      sums_[offset] += value;
    else
      data_[offset] += value;
  }

  void Finish() {
    for (size_t i = 0; i < sums_.size(); ++i)
      data_[i] = static_cast<T>(sums_[i]);
  }

 private:
  TensorAccess write_;
  T *data_;
  const Shape &shape_;
  Shape strides_;
  std::vector<float> sums_;
};

template <class FuncA, class FuncB>
std::pair<Ptr, Ptr> BinaryBackward(const Ptr &grad_output, const Ptr &a,
                                   const Ptr &b, const Shape &a_dims,
                                   const Shape &b_dims, FuncA fn_a,
                                   FuncB fn_b) {
  const auto &shape = grad_output->Dims();
  const auto dtype = grad_output->Dtype();
  if ((a && a->Dtype() != dtype) || (b && b->Dtype() != dtype))
    throw std::invalid_argument("CPU binary gradient type mismatch");
  auto grad_a = std::make_shared<Tensor>(a_dims, dtype);
  auto grad_b = std::make_shared<Tensor>(b_dims, dtype);
  DispatchFloating(dtype, [&]<typename T>() {
    Input<T> dy(*grad_output, shape);
    std::optional<Input<T>> left, right;
    if (a) left.emplace(*a, shape);
    if (b) right.emplace(*b, shape);
    Gradient<T> da(*grad_a, shape), db(*grad_b, shape);
    for (size_t i = 0; i < grad_output->NumElements(); ++i) {
      const auto x = left ? (*left)[i] : Acc<T>(0);
      const auto y = right ? (*right)[i] : Acc<T>(0);
      const auto grad = dy[i];
      da.Add(i, grad * fn_a(x, y));
      db.Add(i, grad * fn_b(x, y));
    }
    da.Finish();
    db.Finish();
  });
  return {grad_a, grad_b};
}
}  // namespace

Ptr SigmoidForward(const Ptr &input) {
  return UnaryForward(input,
                      [](auto x) { return 1.0f / (1.0f + std::exp(-x)); });
}

Ptr SigmoidBackward(const Ptr &output, const Ptr &grad_output) {
  return UnaryBackward(grad_output, output,
                       [](auto y) { return y * (1.f - y); });
}

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return -x; });
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](auto) { return -1.0f; });
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](auto x) { return -1.0f / (x * x); });
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return std::sin(x); });
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](auto x) { return std::cos(x); });
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return std::cos(x); });
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](auto x) { return -std::sin(x); });
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return std::tanh(x); });
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output,
                       [](auto x) { return 1.0f - x * x; });
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryForward(input,
                        [scalar](auto x) { return std::pow(scalar, x); });
  } else {
    return UnaryForward(input,
                        [scalar](auto x) { return std::pow(x, scalar); });
  }
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryBackward(grad_output, input, [scalar](auto x) {
      const auto base = static_cast<decltype(x)>(scalar);
      return std::log(base) * std::pow(base, x);
    });
  } else {
    return UnaryBackward(grad_output, input, [scalar](auto x) {
      const auto exponent = static_cast<decltype(x)>(scalar);
      return exponent * std::pow(x, exponent - 1.0f);
    });
  }
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return 1.0f / std::sqrt(x); });
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](auto x) { return -0.5f / (x * std::sqrt(x)); });
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return std::exp(x); });
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output, [](auto y) { return y; });
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](auto x) { return std::log(x); });
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](auto x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(
      a, b, [](auto x, auto y) { return (x == y) ? 1 : 0; });
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    return CompareScalar(x, scalar, [](auto l, auto r) { return l == r; });
  });
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(a, b,
                                [](auto x, auto y) { return x < y ? 1 : 0; });
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    return CompareScalar(x, scalar, [](auto l, auto r) { return l < r; });
  });
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(
      a, b, [](auto x, auto y) { return (x <= y) ? 1 : 0; });
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    return CompareScalar(x, scalar, [](auto l, auto r) { return l <= r; });
  });
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(a, b,
                                [](auto x, auto y) { return x > y ? 1 : 0; });
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    return CompareScalar(x, scalar, [](auto l, auto r) { return l > r; });
  });
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(
      a, b, [](auto x, auto y) { return (x >= y) ? 1 : 0; });
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    return CompareScalar(x, scalar, [](auto l, auto r) { return l >= r; });
  });
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(a, b, [](auto x, auto y) {
    using Val = decltype(x);
    return (x != Val(0) || y != Val(0)) ? 1 : 0;
  });
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForwardWithInt64(a, b, [](auto x, auto y) {
    using Val = decltype(x);
    return (x != Val(0) && y != Val(0)) ? 1 : 0;
  });
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](auto x, auto y) { return x + y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  if (CurrentLayoutOptions().shared_views &&
      !CurrentLayoutOptions().force_legacy && a_dims == b_dims)
    return {grad_output, grad_output};
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](auto, auto) { return 1.0f; }, [](auto, auto) { return 1.0f; });
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForwardWithInt64(a, [scalar](auto x) {
    using Val = decltype(x);
    return x + static_cast<Val>(scalar);
  });
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](auto) { return 1.0f; });
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](auto x, auto y) { return x - y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](auto, auto) { return 1.f; }, [](auto, auto) { return -1.f; });
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](auto x, auto y) { return x * y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(), [](auto, auto y) { return y; },
      [](auto x, auto) { return x; });
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForward(a, [scalar](auto x) { return x * scalar; });
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  return UnaryBackward(grad_output, nullptr, [scalar](auto) { return scalar; });
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](auto x, auto y) { return x / y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(),
      [](auto, auto y) { return 1 / y; },
      [](auto x, auto y) { return -x / (y * y); });
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ELEMENTWISE_KERNEL(SigmoidForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SigmoidBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivBackward)

#undef REGISTER_CPU_ELEMENTWISE_KERNEL
