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
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

namespace infini_train::kernels::cpu {
namespace {

inline int64_t CalcStridedOffset(int64_t linear_idx, int ndim,
                                 const std::vector<int64_t> &strides,
                                 const std::vector<int64_t> &shape,
                                 const std::vector<int64_t> &out_strides) {
  int64_t offset = 0;
  int64_t rem = linear_idx;
  for (int i = 0; i < ndim; ++i) {
    const int64_t coord = rem / out_strides[i];
    rem %= out_strides[i];
    offset += (shape[i] == 1 ? 0 : coord) * strides[i];
  }
  return offset;
}

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const int64_t numel = static_cast<int64_t>(output->NumElements());
  if (numel == 0) {
    return output;
  }
  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  if (input->IsContiguous()) {
    for (int64_t idx = 0; idx < numel; ++idx) {
      out_ptr[idx] = unary_fn(in_ptr[idx]);
    }
    return output;
  }

  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  const auto out_strides = utils::ComputeDefaultStrides(dims);
  const int ndim = static_cast<int>(dims.size());
  for (int64_t idx = 0; idx < numel; ++idx) {
    const int64_t in_off =
        CalcStridedOffset(idx, ndim, in_strides, dims, out_strides);
    out_ptr[idx] = unary_fn(in_ptr[in_off]);
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const int64_t numel = static_cast<int64_t>(grad_input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  float *dst_ptr = static_cast<float *>(grad_input->DataPtr());
  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;

  if (grad_output->IsContiguous() && (!a || a->IsContiguous())) {
    for (int64_t idx = 0; idx < numel; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      dst_ptr[idx] = g_ptr[idx] * unary_fn(x);
    }
    return grad_input;
  }

  const auto &dims = grad_output->Dims();
  const auto &g_strides = grad_output->Strides();
  const auto a_strides =
      a ? a->Strides() : std::vector<int64_t>(dims.size(), 0);
  const auto out_strides = utils::ComputeDefaultStrides(dims);
  const int ndim = static_cast<int>(dims.size());
  for (int64_t idx = 0; idx < numel; ++idx) {
    const int64_t g_off =
        CalcStridedOffset(idx, ndim, g_strides, dims, out_strides);
    const int64_t a_off =
        a_ptr ? CalcStridedOffset(idx, ndim, a_strides, dims, out_strides) : 0;
    const float x = a_ptr ? a_ptr[a_off] : 0.0f;
    dst_ptr[idx] = g_ptr[g_off] * unary_fn(x);
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default.
  CHECK(a->Dtype() == b->Dtype() && a->NumElements() >= b->NumElements() &&
        (b->NumElements() == 0 || a->NumElements() % b->NumElements() == 0));
  auto out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  if (a->Dims() == b->Dims() && a->IsContiguous() && b->IsContiguous()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[idx]);
    }
    return output;
  }

  const auto out_strides = utils::ComputeDefaultStrides(out_dims);
  const int ndim = static_cast<int>(out_dims.size());

  const auto &a_dims = a->Dims();
  const auto &a_strides = a->Strides();

  std::vector<int64_t> b_padded_dims = b->Dims();
  std::vector<int64_t> b_padded_strides = b->Strides();
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_padded_dims.size(), 1);
  b_padded_strides.insert(b_padded_strides.begin(),
                          ndim - b_padded_strides.size(), 0);

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t tmp = idx;
    int64_t a_offset = 0;
    int64_t b_offset = 0;
    for (int i = 0; i < ndim; ++i) {
      const int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      a_offset += (a_dims[i] == 1 ? 0 : index) * a_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_padded_strides[i];
    }
    out_ptr[idx] = binary_fn(a_ptr[a_offset], b_ptr[b_offset]);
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
  // broadcasting from b to a is assumed by default.
  CHECK(a_dims.size() >= b_dims.size());

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), int64_t{1}, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), int64_t{1}, std::multiplies<int64_t>());

  CHECK_EQ(static_cast<size_t>(a_num_elements), grad_output->NumElements());
  if (a) {
    CHECK_EQ(static_cast<size_t>(a_num_elements), a->NumElements());
  }
  if (b) {
    CHECK_EQ(static_cast<size_t>(b_num_elements), b->NumElements());
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  grad_a->Fill(0.0);
  grad_b->Fill(0.0);
  if (a_num_elements == 0) {
    return {grad_a, grad_b};
  }

  const int ndim = static_cast<int>(a_dims.size());
  const auto out_strides = utils::ComputeDefaultStrides(a_dims);
  const auto &g_strides = grad_output->Strides();
  const auto a_read_strides =
      a ? a->Strides() : std::vector<int64_t>(a_dims.size(), 0);

  std::vector<int64_t> b_padded_dims = b_dims;
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_dims.size(), 1);

  std::vector<int64_t> b_read_strides =
      b ? b->Strides() : utils::ComputeDefaultStrides(b_dims);
  b_read_strides.insert(b_read_strides.begin(), ndim - b_read_strides.size(),
                        0);

  std::vector<int64_t> b_write_strides = utils::ComputeDefaultStrides(b_dims);
  b_write_strides.insert(b_write_strides.begin(),
                         ndim - b_write_strides.size(), 0);

  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const float *b_ptr = b ? static_cast<const float *>(b->DataPtr()) : nullptr;
  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *ga_ptr = static_cast<float *>(grad_a->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_b->DataPtr());

  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    int64_t tmp = idx;
    int64_t g_offset = 0;
    int64_t a_read_off = 0;
    int64_t b_read_off = 0;
    int64_t b_write_off = 0;
    for (int i = 0; i < ndim; ++i) {
      const int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      g_offset += index * g_strides[i];
      a_read_off += (a_dims[i] == 1 ? 0 : index) * a_read_strides[i];
      const int64_t b_idx = (b_padded_dims[i] == 1 ? 0 : index);
      b_read_off += b_idx * b_read_strides[i];
      b_write_off += b_idx * b_write_strides[i];
    }

    const float x = a_ptr ? a_ptr[a_read_off] : 0.0f;
    const float y = b_ptr ? b_ptr[b_read_off] : 0.0f;
    const float grad = g_ptr[g_offset];

    ga_ptr[idx] = grad * fn_a(x, y);
    gb_ptr[b_write_off] += grad * fn_b(x, y);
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
REGISTER_STRIDE_CAPABILITY(
    infini_train::Device::DeviceType::kCPU, Elementwise,
    infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CPU_ELEMENTWISE_KERNEL
