#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {
namespace {
size_t BroadcastIndex(size_t index, const std::vector<int64_t> &out,
                      const std::vector<int64_t> &input) {
  size_t result = 0, stride = 1;
  for (size_t i = input.size(); i-- > 0;) {
    const size_t d = out.size() - input.size() + i;
    auto coord = index % out[d];
    index /= out[d];
    if (input[i] != 1) result += coord * stride;
    stride *= input[i];
  }
  return result;
}
std::vector<int64_t> BroadcastStrides(const Tensor &input, size_t rank) {
  std::vector<int64_t> strides(rank, 0);
  const auto pad = rank - input.Dims().size();
  for (size_t d = 0; d < input.Dims().size(); ++d)
    if (input.Dims()[d] != 1) strides[pad + d] = input.Strides()[d];
  return strides;
}

template <typename Unary>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     Unary unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const auto *src = static_cast<const float *>(input->DataPtr());
  auto *dst = static_cast<float *>(output->DataPtr());
  const auto n = input->NumElements();
  if (input->IsContiguous()) {
    for (size_t i = 0; i < n; ++i) dst[i] = unary_fn(src[i]);
  } else {
    layout::ForEachOffset(
        input->Dims(), input->Strides(),
        [&](size_t i, size_t offset) { dst[i] = unary_fn(src[offset]); });
  }
  return output;
}

template <typename Unary>
std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, Unary unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const auto *src = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const auto *grad = static_cast<const float *>(grad_output->DataPtr());
  auto *dst = static_cast<float *>(grad_input->DataPtr());
  const auto n = grad_output->NumElements();
  if (grad_output->IsContiguous() && (!a || a->IsContiguous())) {
    for (size_t i = 0; i < n; ++i)
      dst[i] = grad[i] * unary_fn(src ? src[i] : 0.0f);
  } else {
    const auto gs =
        grad_output->Dims().empty() ? 0 : grad_output->Strides().back();
    const auto as = !a || a->Dims().empty() ? 0 : a->Strides().back();
    layout::ForEachRow(grad_output->Dims(), [&](size_t row, size_t width) {
      const auto go = grad_output->ElementOffset(row);
      const auto ao = a ? a->ElementOffset(row) : 0;
      for (size_t column = 0; column < width; ++column)
        dst[row + column] = grad[go + column * gs] *
                            unary_fn(src ? src[ao + column * as] : 0.0f);
    });
  }
  return grad_input;
}

template <typename Binary>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b,
                                      Binary binary_fn) {
  CHECK(a->Dtype() == b->Dtype());
  auto out_dims = layout::BroadcastShape(a->Dims(), b->Dims());
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const auto *ap = static_cast<const float *>(a->DataPtr());
  const auto *bp = static_cast<const float *>(b->DataPtr());
  auto *op = static_cast<float *>(output->DataPtr());
  const auto n = output->NumElements();
  if (a->IsContiguous() && b->IsContiguous() && a->Dims() == out_dims) {
    if (b->Dims() == out_dims) {
      for (size_t i = 0; i < n; ++i) op[i] = binary_fn(ap[i], bp[i]);
      return output;
    }
    size_t first = 0;
    while (first < b->Dims().size() && b->Dims()[first] == 1) ++first;
    bool trailing = true;
    for (size_t d = first; d < b->Dims().size(); ++d)
      trailing &=
          b->Dims()[d] == out_dims[out_dims.size() - b->Dims().size() + d];
    if (trailing) {
      const auto bn = b->NumElements();
      if (bn == 1) {
        for (size_t i = 0; i < n; ++i) op[i] = binary_fn(ap[i], bp[0]);
      } else {
        for (size_t row = 0; row < n; row += bn)
          for (size_t i = 0; i < bn; ++i)
            op[row + i] = binary_fn(ap[row + i], bp[i]);
      }
      return output;
    }
  }
  const auto a_strides = BroadcastStrides(*a, out_dims.size());
  const auto b_strides = BroadcastStrides(*b, out_dims.size());
  const auto as = out_dims.empty() ? 0 : a_strides.back();
  const auto bs = out_dims.empty() ? 0 : b_strides.back();
  layout::ForEachRow(out_dims, [&](size_t row, size_t width) {
    const auto ao = layout::Offset(row, out_dims, a_strides);
    const auto bo = layout::Offset(row, out_dims, b_strides);
    for (size_t column = 0; column < width; ++column)
      op[row + column] = binary_fn(ap[ao + column * as], bp[bo + column * bs]);
  });

  return output;
}

template <typename DerivativeA, typename DerivativeB>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    DerivativeA fn_a, DerivativeB fn_b) {
  auto out_dims = layout::BroadcastShape(a_dims, b_dims);
  CHECK(out_dims == grad_output->Dims());
  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  const auto n = grad_output->NumElements();
  if (a_dims == out_dims && b_dims == out_dims && grad_output->IsContiguous() &&
      (!a || a->IsContiguous()) && (!b || b->IsContiguous())) {
    auto *ga = static_cast<float *>(grad_a->DataPtr());
    auto *gb = static_cast<float *>(grad_b->DataPtr());
    const auto *ap = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
    const auto *bp = b ? static_cast<const float *>(b->DataPtr()) : nullptr;
    const auto *grad = static_cast<const float *>(grad_output->DataPtr());
    for (size_t i = 0; i < n; ++i) {
      const float x = ap ? ap[i] : 0.0f, y = bp ? bp[i] : 0.0f;
      ga[i] = grad[i] * fn_a(x, y);
      gb[i] = grad[i] * fn_b(x, y);
    }
    return {grad_a, grad_b};
  }
  grad_a->Fill(0.0f);
  grad_b->Fill(0.0f);
  auto *ga = static_cast<float *>(grad_a->DataPtr());
  auto *gb = static_cast<float *>(grad_b->DataPtr());
  const auto *ap = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const auto *bp = b ? static_cast<const float *>(b->DataPtr()) : nullptr;
  const auto *grad = static_cast<const float *>(grad_output->DataPtr());
  const auto ga_strides = BroadcastStrides(*grad_a, out_dims.size());
  const auto gb_strides = BroadcastStrides(*grad_b, out_dims.size());
  const auto a_strides = a ? BroadcastStrides(*a, out_dims.size()) : ga_strides;
  const auto b_strides = b ? BroadcastStrides(*b, out_dims.size()) : gb_strides;
  const auto gas = out_dims.empty() ? 0 : ga_strides.back();
  const auto gbs = out_dims.empty() ? 0 : gb_strides.back();
  const auto as = out_dims.empty() ? 0 : a_strides.back();
  const auto bs = out_dims.empty() ? 0 : b_strides.back();
  const auto gs = out_dims.empty() ? 0 : grad_output->Strides().back();
  // Gradient destinations use logical input coordinates, even when input
  // storage is expanded or transposed. Keep the original accumulation order.
  layout::ForEachRow(out_dims, [&](size_t row, size_t width) {
    const auto gao = layout::Offset(row, out_dims, ga_strides);
    const auto gbo = layout::Offset(row, out_dims, gb_strides);
    const auto ao = a ? layout::Offset(row, out_dims, a_strides) : 0;
    const auto bo = b ? layout::Offset(row, out_dims, b_strides) : 0;
    const auto go = grad_output->ElementOffset(row);
    for (size_t column = 0; column < width; ++column) {
      const float x = ap ? ap[ao + column * as] : 0.0f;
      const float y = bp ? bp[bo + column * bs] : 0.0f;
      const float g = grad[go + column * gs];
      ga[gao + column * gas] += g * fn_a(x, y);
      gb[gbo + column * gbs] += g * fn_b(x, y);
    }
  });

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
                       [](float x) -> float { return 1.0 - x * x; });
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
  if (a->Dtype() == DataType::kFLOAT32)
    return BinaryForward(
        a, b, [](float x, float y) { return (x == y) ? 1.0f : 0.0f; });
  CHECK(a->Dtype() == b->Dtype());
  auto dims = layout::BroadcastShape(a->Dims(), b->Dims());
  auto result = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto *out = static_cast<float *>(result->DataPtr());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      a->Dtype(),
      [&]<typename T>() {
        const auto *ap = static_cast<const T *>(a->DataPtr());
        const auto *bp = static_cast<const T *>(b->DataPtr());
        for (size_t i = 0; i < result->NumElements(); ++i) {
          const auto av =
              ap[a->ElementOffset(BroadcastIndex(i, dims, a->Dims()))];
          const auto bv =
              bp[b->ElementOffset(BroadcastIndex(i, dims, b->Dims()))];
          if constexpr (std::is_same<T, FP16>::value ||
                        std::is_same<T, BF16>::value)
            out[i] = static_cast<float>(av) == static_cast<float>(bv);
          else
            out[i] = av == bv;
        }
      },
      "CPU Equals");
  return result;
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return x == scalar ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return x < y ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x < scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return (x <= y) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x <= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return x > y ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x > scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return (x >= y) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x >= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) {
    return (x != 0.0f || y != 0.0f) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) {
    return (x != 0.0f && y != 0.0f) ? 1.0f : 0.0f;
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

#define REGISTER_CPU_ELEMENTWISE_KERNEL(kernel_name)       \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)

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
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  EqualsForward,
                                  infini_train::kernels::cpu::EqualsForward,
                                  true, false)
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
