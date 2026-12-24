#include <stdint.h>

#include <cmath>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const int64_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *in_ptr = static_cast<const float *>(input->DataPtr());

  if (input->IsContiguous()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = unary_fn(in_ptr[idx]);
    }
    return output;
  }

  const auto coalesced = CoalesceDimensions(input->Dims(), {input->Strides()});
  const auto &dims = coalesced.dims;
  const auto &in_strides = coalesced.strides_list[0];
  const int ndim = static_cast<int>(dims.size());

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t rem = idx;
    int64_t in_offset = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % dims[d];
      rem /= dims[d];
      in_offset += coord * in_strides[d];
    }
    out_ptr[idx] = unary_fn(in_ptr[in_offset]);
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const int64_t num_elements = grad_input->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }

  float *out_ptr = static_cast<float *>(grad_input->DataPtr());
  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;

  if (grad_output->IsContiguous() && (!a || a->IsContiguous())) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      out_ptr[idx] = g_ptr[idx] * unary_fn(x);
    }
    return grad_input;
  }

  std::vector<int64_t> a_strides =
      a ? a->Strides() : std::vector<int64_t>(grad_output->Dims().size(), 0);
  const auto coalesced = CoalesceDimensions(
      grad_output->Dims(), {grad_output->Strides(), a_strides});
  const auto &dims = coalesced.dims;
  const auto &g_strides = coalesced.strides_list[0];
  const auto &a_cstrides = coalesced.strides_list[1];
  const int ndim = static_cast<int>(dims.size());

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t rem = idx;
    int64_t g_offset = 0;
    int64_t a_offset = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % dims[d];
      rem /= dims[d];
      g_offset += coord * g_strides[d];
      a_offset += coord * a_cstrides[d];
    }
    const float x = a_ptr ? a_ptr[a_offset] : 0.0f;
    out_ptr[idx] = g_ptr[g_offset] * unary_fn(x);
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  CHECK(a->Dtype() == b->Dtype());
  const auto out_dims = ComputeBroadcastShape(a->Dims(), b->Dims());
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const int64_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  if (a->Dims() == out_dims && b->Dims() == out_dims && a->IsContiguous() &&
      b->IsContiguous()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[idx]);
    }
    return output;
  }

  const auto a_bcast_strides =
      ComputeBroadcastStrides(a->Dims(), a->Strides(), out_dims);
  const auto b_bcast_strides =
      ComputeBroadcastStrides(b->Dims(), b->Strides(), out_dims);
  const auto coalesced =
      CoalesceDimensions(out_dims, {a_bcast_strides, b_bcast_strides});
  const auto &dims = coalesced.dims;
  const auto &a_strides = coalesced.strides_list[0];
  const auto &b_strides = coalesced.strides_list[1];
  const int ndim = static_cast<int>(dims.size());

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t rem = idx;
    int64_t a_offset = 0;
    int64_t b_offset = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % dims[d];
      rem /= dims[d];
      a_offset += coord * a_strides[d];
      b_offset += coord * b_strides[d];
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
  const auto &out_dims = grad_output->Dims();
  const int64_t out_num_elements = grad_output->NumElements();
  const int64_t a_num_elements = ComputeNumElements(a_dims);
  const int64_t b_num_elements = ComputeNumElements(b_dims);

  if (a) {
    CHECK_EQ(a_num_elements, a->NumElements());
  }
  if (b) {
    CHECK_EQ(b_num_elements, b->NumElements());
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  if (out_num_elements == 0) {
    grad_a->Fill(0.0);
    grad_b->Fill(0.0);
    return {grad_a, grad_b};
  }

  float *grad_a_ptr = static_cast<float *>(grad_a->DataPtr());
  float *grad_b_ptr = static_cast<float *>(grad_b->DataPtr());
  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const float *b_ptr = b ? static_cast<const float *>(b->DataPtr()) : nullptr;

  if (a_dims == out_dims && b_dims == out_dims && grad_output->IsContiguous() &&
      (!a || a->IsContiguous()) && (!b || b->IsContiguous())) {
    for (int64_t idx = 0; idx < out_num_elements; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      const float y = b_ptr ? b_ptr[idx] : 0.0f;
      const float grad = g_ptr[idx];
      grad_a_ptr[idx] = grad * fn_a(x, y);
      grad_b_ptr[idx] = grad * fn_b(x, y);
    }
    return {grad_a, grad_b};
  }

  grad_a->Fill(0.0);
  grad_b->Fill(0.0);

  const std::vector<int64_t> zero_strides(out_dims.size(), 0);
  const auto g_strides = grad_output->Strides();
  const auto in_a_strides =
      a ? ComputeBroadcastStrides(a->Dims(), a->Strides(), out_dims)
        : zero_strides;
  const auto in_b_strides =
      b ? ComputeBroadcastStrides(b->Dims(), b->Strides(), out_dims)
        : zero_strides;
  const auto out_a_strides =
      ComputeBroadcastStrides(a_dims, grad_a->Strides(), out_dims);
  const auto out_b_strides =
      ComputeBroadcastStrides(b_dims, grad_b->Strides(), out_dims);

  const auto coalesced = CoalesceDimensions(
      out_dims,
      {g_strides, in_a_strides, in_b_strides, out_a_strides, out_b_strides});
  const auto &dims = coalesced.dims;
  const auto &c_g_strides = coalesced.strides_list[0];
  const auto &c_in_a_strides = coalesced.strides_list[1];
  const auto &c_in_b_strides = coalesced.strides_list[2];
  const auto &c_out_a_strides = coalesced.strides_list[3];
  const auto &c_out_b_strides = coalesced.strides_list[4];
  const int ndim = static_cast<int>(dims.size());

  for (int64_t idx = 0; idx < out_num_elements; ++idx) {
    int64_t rem = idx;
    int64_t g_off = 0;
    int64_t in_a_off = 0;
    int64_t in_b_off = 0;
    int64_t out_a_off = 0;
    int64_t out_b_off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % dims[d];
      rem /= dims[d];
      g_off += coord * c_g_strides[d];
      in_a_off += coord * c_in_a_strides[d];
      in_b_off += coord * c_in_b_strides[d];
      out_a_off += coord * c_out_a_strides[d];
      out_b_off += coord * c_out_b_strides[d];
    }

    const float x = a_ptr ? a_ptr[in_a_off] : 0.0f;
    const float y = b_ptr ? b_ptr[in_b_off] : 0.0f;
    const float grad = g_ptr[g_off];

    grad_a_ptr[out_a_off] += grad * fn_a(x, y);
    grad_b_ptr[out_b_off] += grad * fn_b(x, y);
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

#undef REGISTER_CPU_ELEMENTWISE_KERNEL
