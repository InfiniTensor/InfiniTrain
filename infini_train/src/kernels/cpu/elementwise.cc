#include <stddef.h>
#include <stdint.h>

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
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const bool contiguous = input->IsContiguous();
  for (int64_t idx = 0; idx < output->NumElements(); ++idx) {
    static_cast<float *>(output->DataPtr())[idx] =
        unary_fn(static_cast<const float *>(
            input->DataPtr())[contiguous ? idx : input->LogicalOffset(idx)]);
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  for (int idx = 0; idx < grad_input->NumElements(); ++idx) {
    const float x = a ? static_cast<float *>(a->DataPtr())[idx] : 0.0f;
    const float grad = static_cast<float *>(grad_output->DataPtr())[idx];
    static_cast<float *>(grad_input->DataPtr())[idx] = grad * unary_fn(x);
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default
  CHECK(a->Dtype() == b->Dtype());
  auto out_dims = a->Dims();
  CHECK_GE(out_dims.size(), b->Dims().size());
  for (size_t axis = 0; axis < b->Dims().size(); ++axis) {
    const auto out_axis = out_dims.size() - b->Dims().size() + axis;
    CHECK(b->Dims()[axis] == 1 || b->Dims()[axis] == out_dims[out_axis]);
  }
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  int64_t num_elements = output->NumElements();

  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = b->Strides();
  const bool a_contiguous = a->IsContiguous();

  int ndim = out_dims.size();
  std::vector<int64_t> b_padded_dims = b->Dims();
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_padded_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<float *>(a->DataPtr());
  const float *b_ptr = static_cast<float *>(b->DataPtr());

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t tmp = idx, b_offset = 0;
    for (int i = 0; i < ndim; ++i) {
      int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
    }
    out_ptr[idx] = binary_fn(a_ptr[a_contiguous ? idx : a->LogicalOffset(idx)],
                             b_ptr[b_offset]);
  }

  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default
  CHECK(a_dims.size() >= b_dims.size());

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());

  CHECK(a_num_elements == grad_output->NumElements());
  if (a) {
    CHECK_EQ(a_num_elements, a->NumElements());
  }
  if (b) {
    CHECK_EQ(b_num_elements, b->NumElements());
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  grad_a->Fill(0.0);
  grad_b->Fill(0.0);

  int ndim = a_dims.size();
  auto out_strides = ComputeStrides(a_dims);
  auto b_strides = ComputeStrides(b_dims);
  std::vector<int64_t> b_padded_dims = b_dims;
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    int64_t tmp = idx, b_offset = 0;
    for (size_t i = 0; i < ndim; ++i) {
      int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
    }

    const float x = a ? static_cast<const float *>(a->DataPtr())[idx] : 0.0f;
    const float y =
        b ? static_cast<const float *>(b->DataPtr())[b_offset] : 0.0f;
    const float grad = static_cast<const float *>(grad_output->DataPtr())[idx];

    static_cast<float *>(grad_a->DataPtr())[idx] = grad * fn_a(x, y);
    static_cast<float *>(grad_b->DataPtr())[b_offset] += grad * fn_b(x, y);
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

constexpr auto kPointwiseInput = OperandLayout::kStridedFloat32;

#define REGISTER_CPU_ELEMENTWISE_KERNEL(name, ...) \
  REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCPU, name, name, __VA_ARGS__)

REGISTER_CPU_ELEMENTWISE_KERNEL(NegForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(OrForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(AndForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarForward, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivForward, kPointwiseInput, kPointwiseInput)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivBackward)

#undef REGISTER_CPU_ELEMENTWISE_KERNEL

}  // namespace infini_train::kernels::cpu
