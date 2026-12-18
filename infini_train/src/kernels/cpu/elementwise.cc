#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  const DataType dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype);
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          out_ptr[idx] =
              static_cast<T>(unary_fn(static_cast<float>(in_ptr[idx])));
        }
      },
      "CPU UnaryForward");
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  const DataType grad_dtype = grad_output->Dtype();
  const DataType a_dtype = a ? a->Dtype() : grad_dtype;
  const DataType promoted_type = PromoteDataTypes(grad_dtype, a_dtype);

  auto grad_output_promoted =
      grad_dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto a_promoted = (!a || a_dtype == promoted_type)
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));

  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), promoted_type);
  const int64_t num_elements = static_cast<int64_t>(grad_input->NumElements());
  if (num_elements == 0) {
    return grad_input;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      promoted_type,
      [&]<typename T>() {
        const auto *go_ptr =
            static_cast<const T *>(grad_output_promoted->DataPtr());
        const auto *a_ptr = a_promoted
                                ? static_cast<const T *>(a_promoted->DataPtr())
                                : nullptr;
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          const float x = a_ptr ? static_cast<float>(a_ptr[idx]) : 0.0f;
          const float grad = static_cast<float>(go_ptr[idx]);
          gi_ptr[idx] = static_cast<T>(grad * unary_fn(x));
        }
      },
      "CPU UnaryBackward");
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = b_dtype == promoted_type
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  // Only one-way broadcasting from b to a is assumed by default.
  CHECK(a->NumElements() >= b->NumElements() &&
        a->NumElements() % b->NumElements() == 0);
  auto out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, promoted_type);
  int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }

  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());

  int ndim = static_cast<int>(out_dims.size());
  std::vector<int64_t> b_padded_dims = b->Dims();
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_padded_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      promoted_type,
      [&]<typename T>() {
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        const auto *a_ptr = static_cast<const T *>(a_promoted->DataPtr());
        const auto *b_ptr = static_cast<const T *>(b_promoted->DataPtr());
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          int64_t tmp = idx, b_offset = 0;
          for (int i = 0; i < ndim; ++i) {
            int64_t index = tmp / out_strides[i];
            tmp %= out_strides[i];
            b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
          }
          out_ptr[idx] =
              static_cast<T>(binary_fn(static_cast<float>(a_ptr[idx]),
                                       static_cast<float>(b_ptr[b_offset])));
        }
      },
      "CPU BinaryForward");

  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  // Only one-way broadcasting from b to a is assumed by default.
  CHECK(a_dims.size() >= b_dims.size());

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());

  CHECK(a_num_elements == static_cast<int64_t>(grad_output->NumElements()));
  if (a) {
    CHECK_EQ(a_num_elements, static_cast<int64_t>(a->NumElements()));
  }
  if (b) {
    CHECK_EQ(b_num_elements, static_cast<int64_t>(b->NumElements()));
  }

  const DataType grad_dtype = grad_output->Dtype();
  const DataType a_dtype = a ? a->Dtype() : grad_dtype;
  const DataType b_dtype = b ? b->Dtype() : grad_dtype;
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto a_promoted = (!a || a->Dtype() == promoted_type)
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = (!b || b->Dtype() == promoted_type)
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  auto grad_output_promoted =
      grad_dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));

  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type);
  if (a_num_elements == 0) {
    return {grad_a, grad_b};
  }

  int ndim = static_cast<int>(a_dims.size());
  auto out_strides = ComputeStrides(a_dims);
  auto b_strides = ComputeStrides(b_dims);
  std::vector<int64_t> b_padded_dims = b_dims;
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      promoted_type,
      [&]<typename T>() {
        const auto *a_ptr = a_promoted
                                ? static_cast<const T *>(a_promoted->DataPtr())
                                : nullptr;
        const auto *b_ptr = b_promoted
                                ? static_cast<const T *>(b_promoted->DataPtr())
                                : nullptr;
        const auto *go_ptr =
            static_cast<const T *>(grad_output_promoted->DataPtr());
        auto *ga_ptr = static_cast<T *>(grad_a->DataPtr());
        auto *gb_ptr = static_cast<T *>(grad_b->DataPtr());
        std::vector<float> grad_b_acc;
        if constexpr (std::is_same_v<T, float>) {
          std::fill_n(gb_ptr, b_num_elements, 0.0f);
        } else {
          grad_b_acc.assign(static_cast<size_t>(b_num_elements), 0.0f);
        }

        for (int64_t idx = 0; idx < a_num_elements; ++idx) {
          int64_t tmp = idx, b_offset = 0;
          for (int i = 0; i < ndim; ++i) {
            int64_t index = tmp / out_strides[i];
            tmp %= out_strides[i];
            b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
          }

          const float x = a_ptr ? static_cast<float>(a_ptr[idx]) : 0.0f;
          const float y = b_ptr ? static_cast<float>(b_ptr[b_offset]) : 0.0f;
          const float grad = static_cast<float>(go_ptr[idx]);

          ga_ptr[idx] = static_cast<T>(grad * fn_a(x, y));
          if constexpr (std::is_same_v<T, float>) {
            gb_ptr[b_offset] += grad * fn_b(x, y);
          } else {
            grad_b_acc[static_cast<size_t>(b_offset)] += grad * fn_b(x, y);
          }
        }
        if constexpr (!std::is_same_v<T, float>) {
          for (int64_t idx = 0; idx < b_num_elements; ++idx) {
            gb_ptr[idx] = static_cast<T>(grad_b_acc[static_cast<size_t>(idx)]);
          }
        }
      },
      "CPU BinaryBackward");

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
  return BinaryForward(a, b,
                       [](float x, float y) { return (x == y) ? 1.0f : 0.0f; });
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
