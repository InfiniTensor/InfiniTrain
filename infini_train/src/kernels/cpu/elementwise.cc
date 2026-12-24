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
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::vector<int64_t> ComputeBroadcastDimsCpu(const std::vector<int64_t> &a_dims,
                                             const std::vector<int64_t> &b_dims) {
  const size_t ndim = std::max(a_dims.size(), b_dims.size());
  std::vector<int64_t> out_dims(ndim, 1);
  const size_t a_pad = ndim - a_dims.size();
  const size_t b_pad = ndim - b_dims.size();
  for (size_t i = 0; i < ndim; ++i) {
    const int64_t da = (i < a_pad) ? 1 : a_dims[i - a_pad];
    const int64_t db = (i < b_pad) ? 1 : b_dims[i - b_pad];
    CHECK(da == db || da == 1 || db == 1)
        << "CPU BinaryForward/Backward: incompatible broadcast shapes at dim "
        << i << " (" << da << " vs " << db << ")";
    out_dims[i] = (da == 0 || db == 0) ? 0 : std::max(da, db);
  }
  return out_dims;
}

std::vector<int64_t> BuildBroadcastStridesCpu(
    const std::vector<int64_t> &in_dims,
    const std::vector<int64_t> &in_strides,
    const std::vector<int64_t> &out_dims) {
  const size_t ndim = out_dims.size();
  CHECK_LE(in_dims.size(), ndim);
  const size_t pad = ndim - in_dims.size();
  std::vector<int64_t> out_strides(ndim, 0);
  for (size_t i = 0; i < ndim; ++i) {
    if (i < pad) {
      out_strides[i] = 0;
    } else {
      const int64_t d = in_dims[i - pad];
      CHECK(d == out_dims[i] || d == 1);
      out_strides[i] = (d == 1) ? 0 : in_strides[i - pad];
    }
  }
  return out_strides;
}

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

  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  const int ndim = static_cast<int>(dims.size());
  std::vector<int64_t> coords(ndim, 0);
  int64_t in_off = 0;
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    out_ptr[idx] = unary_fn(in_ptr[in_off]);
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      in_off += in_strides[d];
      if (coords[d] < dims[d]) {
        break;
      }
      in_off -= coords[d] * in_strides[d];
      coords[d] = 0;
    }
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
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;

  if (grad_output->IsContiguous() && (!a || a->IsContiguous())) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      gi_ptr[idx] = go_ptr[idx] * unary_fn(x);
    }
    return grad_input;
  }

  const auto &dims = grad_output->Dims();
  const auto &go_strides = grad_output->Strides();
  const int ndim = static_cast<int>(dims.size());
  std::vector<int64_t> a_strides =
      a ? a->Strides() : std::vector<int64_t>(ndim, 0);
  std::vector<int64_t> coords(ndim, 0);
  int64_t go_off = 0;
  int64_t a_off = 0;
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    const float x = a_ptr ? a_ptr[a_off] : 0.0f;
    gi_ptr[idx] = go_ptr[go_off] * unary_fn(x);
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      go_off += go_strides[d];
      a_off += a_strides[d];
      if (coords[d] < dims[d]) {
        break;
      }
      go_off -= coords[d] * go_strides[d];
      a_off -= coords[d] * a_strides[d];
      coords[d] = 0;
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  CHECK(a->Dtype() == b->Dtype());
  const auto out_dims = ComputeBroadcastDimsCpu(a->Dims(), b->Dims());
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const int64_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  if (a->IsContiguous() && b->IsContiguous() && a->Dims() == b->Dims()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[idx]);
    }
    return output;
  }

  const auto a_strides =
      BuildBroadcastStridesCpu(a->Dims(), a->Strides(), out_dims);
  const auto b_strides =
      BuildBroadcastStridesCpu(b->Dims(), b->Strides(), out_dims);
  const int ndim = static_cast<int>(out_dims.size());
  std::vector<int64_t> coords(ndim, 0);
  int64_t a_off = 0;
  int64_t b_off = 0;
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    out_ptr[idx] = binary_fn(a_ptr[a_off], b_ptr[b_off]);
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      a_off += a_strides[d];
      b_off += b_strides[d];
      if (coords[d] < out_dims[d]) {
        break;
      }
      a_off -= coords[d] * a_strides[d];
      b_off -= coords[d] * b_strides[d];
      coords[d] = 0;
    }
  }
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  const auto expected_out_dims = ComputeBroadcastDimsCpu(a_dims, b_dims);
  const auto &out_dims = grad_output->Dims();
  CHECK(out_dims == expected_out_dims);

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t out_num_elements = grad_output->NumElements();

  if (a) {
    CHECK(a->Dims() == a_dims);
  }
  if (b) {
    CHECK(b->Dims() == b_dims);
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  if (out_num_elements == 0) {
    if (a_num_elements > 0) {
      grad_a->Fill(0.0);
    }
    if (b_num_elements > 0) {
      grad_b->Fill(0.0);
    }
    return {grad_a, grad_b};
  }

  float *ga_ptr = static_cast<float *>(grad_a->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_b->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const float *b_ptr = b ? static_cast<const float *>(b->DataPtr()) : nullptr;

  const bool a_broadcast = (a_dims != out_dims);
  const bool b_broadcast = (b_dims != out_dims);

  if (!a_broadcast && !b_broadcast && grad_output->IsContiguous() &&
      (!a || a->IsContiguous()) && (!b || b->IsContiguous())) {
    for (int64_t idx = 0; idx < out_num_elements; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      const float y = b_ptr ? b_ptr[idx] : 0.0f;
      const float grad = go_ptr[idx];
      ga_ptr[idx] = grad * fn_a(x, y);
      gb_ptr[idx] = grad * fn_b(x, y);
    }
    return {grad_a, grad_b};
  }

  if (a_broadcast) {
    grad_a->Fill(0.0);
  }
  if (b_broadcast) {
    grad_b->Fill(0.0);
  }

  const int ndim = static_cast<int>(out_dims.size());
  const auto &go_strides = grad_output->Strides();
  const auto a_in_strides =
      a ? BuildBroadcastStridesCpu(a_dims, a->Strides(), out_dims)
        : std::vector<int64_t>(ndim, 0);
  const auto b_in_strides =
      b ? BuildBroadcastStridesCpu(b_dims, b->Strides(), out_dims)
        : std::vector<int64_t>(ndim, 0);
  const auto a_out_strides =
      BuildBroadcastStridesCpu(a_dims, ComputeStrides(a_dims), out_dims);
  const auto b_out_strides =
      BuildBroadcastStridesCpu(b_dims, ComputeStrides(b_dims), out_dims);

  std::vector<int64_t> coords(ndim, 0);
  int64_t go_off = 0;
  int64_t a_in_off = 0;
  int64_t b_in_off = 0;
  int64_t a_out_off = 0;
  int64_t b_out_off = 0;

  for (int64_t idx = 0; idx < out_num_elements; ++idx) {
    const float x = a_ptr ? a_ptr[a_in_off] : 0.0f;
    const float y = b_ptr ? b_ptr[b_in_off] : 0.0f;
    const float grad = go_ptr[go_off];

    if (a_broadcast) {
      ga_ptr[a_out_off] += grad * fn_a(x, y);
    } else {
      ga_ptr[idx] = grad * fn_a(x, y);
    }
    if (b_broadcast) {
      gb_ptr[b_out_off] += grad * fn_b(x, y);
    } else {
      gb_ptr[idx] = grad * fn_b(x, y);
    }

    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      go_off += go_strides[d];
      a_in_off += a_in_strides[d];
      b_in_off += b_in_strides[d];
      a_out_off += a_out_strides[d];
      b_out_off += b_out_strides[d];
      if (coords[d] < out_dims[d]) {
        break;
      }
      go_off -= coords[d] * go_strides[d];
      a_in_off -= coords[d] * a_in_strides[d];
      b_in_off -= coords[d] * b_in_strides[d];
      a_out_off -= coords[d] * a_out_strides[d];
      b_out_off -= coords[d] * b_out_strides[d];
      coords[d] = 0;
    }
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
