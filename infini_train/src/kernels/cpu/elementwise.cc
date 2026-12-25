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
// 把 dims/strides 右对齐补齐到 ndim；size==1 的维度步长记为 0（广播读同一元素）
void PadDimsAndStrides(const std::vector<int64_t> &dims,
                       const std::vector<int64_t> &strides, size_t ndim,
                       std::vector<int64_t> *padded_dims,
                       std::vector<int64_t> *padded_strides) {
  padded_dims->assign(ndim, 1);
  padded_strides->assign(ndim, 0);
  const size_t offset = ndim - dims.size();
  for (size_t i = 0; i < dims.size(); ++i) {
    (*padded_dims)[offset + i] = dims[i];
    (*padded_strides)[offset + i] = dims[i] == 1 ? 0 : strides[i];
  }
}

// 多索引里程表：按行主序遍历 out_dims，同时维护各操作数的线性偏移
class Odometer {
 public:
  explicit Odometer(const std::vector<int64_t> &dims)
      : dims_(dims), index_(dims.size(), 0) {}

  void Advance(const std::vector<const std::vector<int64_t> *> &strides,
               std::vector<int64_t> *offsets) {
    for (int d = static_cast<int>(dims_.size()) - 1; d >= 0; --d) {
      for (size_t k = 0; k < strides.size(); ++k) {
        (*offsets)[k] += (*strides[k])[d];
      }
      if (++index_[d] < dims_[d]) {
        return;
      }
      index_[d] = 0;
      for (size_t k = 0; k < strides.size(); ++k) {
        (*offsets)[k] -= (*strides[k])[d] * dims_[d];
      }
    }
  }

 private:
  const std::vector<int64_t> &dims_;
  std::vector<int64_t> index_;
};

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  const auto &out_strides = output->Strides();
  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  std::vector<int64_t> offsets = {0, 0};
  Odometer it(dims);
  for (int64_t idx = 0; idx < static_cast<int64_t>(output->NumElements());
       ++idx) {
    out_ptr[offsets[0]] = unary_fn(in_ptr[offsets[1]]);
    it.Advance({&out_strides, &in_strides}, &offsets);
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const auto &dims = grad_output->Dims();
  const auto &go_strides = grad_output->Strides();
  const auto &gi_strides = grad_input->Strides();
  // a 的维度可能少于 grad_output（广播），右对齐补齐后再参与遍历
  std::vector<int64_t> a_dims, a_strides;
  PadDimsAndStrides(a ? a->Dims() : dims, a ? a->Strides() : go_strides,
                    dims.size(), &a_dims, &a_strides);
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  std::vector<int64_t> offsets = {0, 0, 0};
  Odometer it(dims);
  for (int64_t idx = 0; idx < static_cast<int64_t>(grad_input->NumElements());
       ++idx) {
    const float x = a_ptr ? a_ptr[offsets[2]] : 0.0f;
    gi_ptr[offsets[0]] = go_ptr[offsets[1]] * unary_fn(x);
    it.Advance({&gi_strides, &go_strides, &a_strides}, &offsets);
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  // 支持任意 stride 与单向广播（b 广播到 a 的形状）
  CHECK(a->Dtype() == b->Dtype());
  CHECK(a->NumElements() >= b->NumElements() &&
        a->NumElements() % b->NumElements() == 0);

  const auto out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }

  const size_t ndim = out_dims.size();
  std::vector<int64_t> a_dims, a_strides, b_dims, b_strides;
  PadDimsAndStrides(a->Dims(), a->Strides(), ndim, &a_dims, &a_strides);
  PadDimsAndStrides(b->Dims(), b->Strides(), ndim, &b_dims, &b_strides);
  const auto &out_strides = output->Strides();

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  std::vector<int64_t> offsets = {0, 0, 0};
  Odometer it(out_dims);
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    out_ptr[offsets[0]] = binary_fn(a_ptr[offsets[1]], b_ptr[offsets[2]]);
    it.Advance({&out_strides, &a_strides, &b_strides}, &offsets);
  }

  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  // 支持任意 stride 与单向广播（b 广播到 a 的形状）
  CHECK(a_dims.size() >= b_dims.size());

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());

  CHECK(a_num_elements == static_cast<int64_t>(grad_output->NumElements()));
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
  if (a_num_elements == 0) {
    return {grad_a, grad_b};
  }

  const size_t ndim = a_dims.size();
  std::vector<int64_t> pad_a_dims, pad_a_strides, pad_b_dims, pad_b_strides;
  PadDimsAndStrides(a ? a->Dims() : a_dims,
                    a ? a->Strides() : ComputeStrides(a_dims), ndim,
                    &pad_a_dims, &pad_a_strides);
  PadDimsAndStrides(b_dims, b ? b->Strides() : ComputeStrides(b_dims), ndim,
                    &pad_b_dims, &pad_b_strides);
  // grad_a / grad_b 的形状分别是 a_dims / b_dims，需要右对齐补齐到 ndim，
  // 缺失的高维步长记 0（广播维度的梯度累加到同一元素）。
  std::vector<int64_t> pad_ga_dims, pad_ga_strides, pad_gb_dims, pad_gb_strides;
  PadDimsAndStrides(a_dims, grad_a->Strides(), ndim, &pad_ga_dims,
                    &pad_ga_strides);
  PadDimsAndStrides(b_dims, grad_b->Strides(), ndim, &pad_gb_dims,
                    &pad_gb_strides);
  const auto &go_strides = grad_output->Strides();

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const float *b_ptr = b ? static_cast<const float *>(b->DataPtr()) : nullptr;
  float *ga_ptr = static_cast<float *>(grad_a->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_b->DataPtr());

  std::vector<int64_t> offsets = {0, 0, 0, 0, 0};
  Odometer it(a_dims);
  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    const float x = a_ptr ? a_ptr[offsets[1]] : 0.0f;
    const float y = b_ptr ? b_ptr[offsets[2]] : 0.0f;
    const float grad = go_ptr[offsets[0]];
    ga_ptr[offsets[3]] = grad * fn_a(x, y);
    gb_ptr[offsets[4]] += grad * fn_b(x, y);
    it.Advance({&go_strides, &pad_a_strides, &pad_b_strides, &pad_ga_strides,
                &pad_gb_strides},
               &offsets);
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
