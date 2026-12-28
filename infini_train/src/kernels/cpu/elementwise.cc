#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <functional>
#include <memory>
#include <ostream>
#include <type_traits>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto *out = static_cast<float *>(output->DataPtr());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in = static_cast<const T *>(input->DataPtr());
        for (size_t i = 0; i < input->NumElements(); ++i) {
          out[i] = unary_fn(common::cpu::Cast<float>(in[i]));
        }
      },
      "CPU UnaryForward");
  return output;
}

// Convert each backward input independently via the typed CPU Cast kernel.
// Keep FP32 inputs in place and retain converted storage for the whole loop.
std::shared_ptr<Tensor> AsFloat(const std::shared_ptr<Tensor> &input) {
  if (!input || input->Dtype() == DataType::kFLOAT32) {
    return input;
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Cast"}, input, DataType::kFLOAT32);
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  CHECK(!a || a->Dims() == grad_output->Dims());
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const auto saved = AsFloat(a);
  const auto upstream = AsFloat(grad_output);
  const auto *x =
      saved ? static_cast<const float *>(saved->DataPtr()) : nullptr;
  const auto *grad = static_cast<const float *>(upstream->DataPtr());
  auto *out = static_cast<float *>(grad_input->DataPtr());
  for (size_t i = 0; i < grad_input->NumElements(); ++i) {
    out[i] = grad[i] * unary_fn(x ? x[i] : 0.0f);
  }
  return grad_input;
}

template <typename T>
auto NativeCompareValue(T v) {
  if constexpr (std::is_same_v<T, FP16> || std::is_same_v<T, BF16>) {
    return common::cpu::Cast<float>(v);
  } else {
    return v;
  }
}

template <typename BinaryOp>
std::shared_ptr<Tensor> BinaryForwardTyped(const std::shared_ptr<Tensor> &a,
                                           const std::shared_ptr<Tensor> &b,
                                           BinaryOp &&binary_fn) {
  CHECK(layout::IsOneWayBroadcastable(a->Dims(), b->Dims()))
      << "CPU BinaryForward: cannot broadcast second operand to first";
  CHECK(a->Dtype() == b->Dtype());
  const auto &out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const int64_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }

  auto out_strides = layout::ContiguousStrides(out_dims);
  auto b_strides = layout::ContiguousStrides(b->Dims());

  int ndim = out_dims.size();
  std::vector<int64_t> b_padded_dims = b->Dims();
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_padded_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  float *out_ptr = static_cast<float *>(output->DataPtr());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      a->Dtype(),
      [&]<typename T>() {
        const T *a_ptr = static_cast<const T *>(a->DataPtr());
        const T *b_ptr = static_cast<const T *>(b->DataPtr());
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          int64_t tmp = idx, b_offset = 0;
          for (int i = 0; i < ndim; ++i) {
            int64_t index = tmp / out_strides[i];
            tmp %= out_strides[i];
            b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
          }
          out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[b_offset]);
        }
      },
      "CPU BinaryForward");

  return output;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  return BinaryForwardTyped(a, b, [&](auto x, auto y) {
    return binary_fn(common::cpu::Cast<float>(x), common::cpu::Cast<float>(y));
  });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  CHECK(layout::IsOneWayBroadcastable(a_dims, b_dims))
      << "CPU BinaryBackward: cannot broadcast second operand to first";
  CHECK(grad_output->Dims() == a_dims);
  CHECK(!a || a->Dims() == a_dims);
  CHECK(!b || b->Dims() == b_dims);

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  if (grad_b->NumElements() != 0) {
    grad_b->Fill(0.0f);
  }
  if (grad_output->NumElements() == 0) {
    return {grad_a, grad_b};
  }

  const auto saved_a = AsFloat(a);
  const auto saved_b = AsFloat(b);
  const auto upstream = AsFloat(grad_output);
  const auto *xs =
      saved_a ? static_cast<const float *>(saved_a->DataPtr()) : nullptr;
  const auto *ys =
      saved_b ? static_cast<const float *>(saved_b->DataPtr()) : nullptr;
  const auto *grad = static_cast<const float *>(upstream->DataPtr());
  auto *da = static_cast<float *>(grad_a->DataPtr());
  auto *db = static_cast<float *>(grad_b->DataPtr());

  const size_t ndim = a_dims.size();
  auto out_strides = layout::ContiguousStrides(a_dims);
  auto b_strides = layout::ContiguousStrides(b_dims);
  std::vector<int64_t> b_padded_dims = b_dims;
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  for (int64_t idx = 0; idx < static_cast<int64_t>(grad_output->NumElements());
       ++idx) {
    int64_t tmp = idx, b_offset = 0;
    for (size_t i = 0; i < ndim; ++i) {
      int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
    }

    const float x = xs ? xs[idx] : 0.0f;
    const float y = ys ? ys[b_offset] : 0.0f;
    da[idx] = grad[idx] * fn_a(x, y);
    db[b_offset] += grad[idx] * fn_b(x, y);
  }
  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return -x; });
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](float) { return -1.0f; });
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](float x) { return -1.0f / (x * x); });
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return sinf(x); });
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return cosf(x); });
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return cosf(x); });
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return -sinf(x); });
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return tanhf(x); });
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output,
                       [](float x) { return 1.0 - x * x; });
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryForward(input, [scalar](float x) { return powf(scalar, x); });
  } else {
    return UnaryForward(input, [scalar](float x) { return powf(x, scalar); });
  }
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryBackward(grad_output, input, [scalar](float x) {
      return std::log(scalar) * powf(scalar, x);
    });
  } else {
    return UnaryBackward(grad_output, input, [scalar](float x) {
      return scalar * powf(x, scalar - 1.0f);
    });
  }
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return 1.0f / std::sqrt(x); });
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](float x) { return -0.5f / (x * std::sqrt(x)); });
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return std::exp(x); });
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output, [](float y) { return y; });
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return std::log(x); });
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    return (NativeCompareValue(x) == NativeCompareValue(y)) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return x == scalar ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    return (NativeCompareValue(x) < NativeCompareValue(y)) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x < scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    return (NativeCompareValue(x) <= NativeCompareValue(y)) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x <= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    return (NativeCompareValue(x) > NativeCompareValue(y)) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x > scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    return (NativeCompareValue(x) >= NativeCompareValue(y)) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x >= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    const auto xv = NativeCompareValue(x);
    const auto yv = NativeCompareValue(y);
    return (xv != decltype(xv){0} || yv != decltype(yv){0}) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForwardTyped(a, b, [](auto x, auto y) {
    const auto xv = NativeCompareValue(x);
    const auto yv = NativeCompareValue(y);
    return (xv != decltype(xv){0} && yv != decltype(yv){0}) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x + y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](float, float) { return 1.0f; }, [](float, float) { return 1.0f; });
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForward(a, [scalar](float x) { return x + scalar; });
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](float) { return 1.0f; });
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x - y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](float, float) { return 1.f; }, [](float, float) { return -1.f; });
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x * y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(), [](float, float y) { return y; },
      [](float x, float) { return x; });
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForward(a, [scalar](float x) { return x * scalar; });
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  return UnaryBackward(grad_output, nullptr,
                       [scalar](float) { return scalar; });
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x / y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(),
      [](float, float y) { return 1 / y; },
      [](float x, float y) { return -x / (y * y); });
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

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
