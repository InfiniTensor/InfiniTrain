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

// Enumerates the logical elements of a (possibly strided or broadcast) view in
// row-major order while tracking the matching storage offset.
class StridedIndexer {
 public:
  StridedIndexer(const std::vector<int64_t> &dims,
                 const std::vector<int64_t> &effective_strides)
      : dims_(dims), strides_(effective_strides), coord_(dims.size(), 0) {}

  int64_t offset() const { return offset_; }

  void Next() {
    for (int64_t dim = static_cast<int64_t>(dims_.size()) - 1; dim >= 0;
         --dim) {
      if (++coord_[dim] < dims_[dim]) {
        offset_ += strides_[dim];
        return;
      }
      coord_[dim] = 0;
      offset_ -= (dims_[dim] - 1) * strides_[dim];
    }
  }

 private:
  std::vector<int64_t> dims_;
  std::vector<int64_t> strides_;
  std::vector<int64_t> coord_;
  int64_t offset_ = 0;
};

// Strides of an operand right-aligned to `out_dims`. Broadcast dimensions
// (operand size 1 or missing) get stride 0, so they repeat the same element.
std::vector<int64_t> BroadcastStrides(
    const std::vector<int64_t> &out_dims,
    const std::vector<int64_t> &operand_dims,
    const std::vector<int64_t> &operand_strides) {
  CHECK_LE(operand_dims.size(), out_dims.size());
  std::vector<int64_t> effective(out_dims.size(), 0);
  const size_t extra = out_dims.size() - operand_dims.size();
  for (size_t i = 0; i < operand_dims.size(); ++i) {
    if (operand_dims[i] != 1) {
      effective[i + extra] = operand_strides[i];
    }
  }
  return effective;
}

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<float(float)> unary_fn) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (input->IsContiguous()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = unary_fn(in_ptr[idx]);
    }
    return output;
  }

  StridedIndexer cursor(input->Dims(), input->Strides());
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    out_ptr[idx] = unary_fn(in_ptr[cursor.offset()]);
    cursor.Next();
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<float(float)> unary_fn) {
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  auto *out_ptr = static_cast<float *>(grad_input->DataPtr());
  const auto *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
  const auto *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const int64_t num_elements = static_cast<int64_t>(grad_input->NumElements());
  if (grad_output->IsContiguous() && (a_ptr == nullptr || a->IsContiguous())) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      const float x = a_ptr ? a_ptr[idx] : 0.0f;
      out_ptr[idx] = grad_ptr[idx] * unary_fn(x);
    }
    return grad_input;
  }

  const auto &out_dims = grad_output->Dims();
  const auto zero_strides = std::vector<int64_t>(out_dims.size(), 0);
  StridedIndexer grad_cursor(out_dims, grad_output->Strides());
  StridedIndexer a_cursor(out_dims, a ? a->Strides() : zero_strides);
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    const float grad = grad_ptr[grad_cursor.offset()];
    const float x = a_ptr ? a_ptr[a_cursor.offset()] : 0.0f;
    out_ptr[idx] = grad * unary_fn(x);
    grad_cursor.Next();
    a_cursor.Next();
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<float(float, float)> binary_fn) {
  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default
  CHECK(a->Dtype() == b->Dtype() && a->NumElements() >= b->NumElements() &&
        a->NumElements() % b->NumElements() == 0);
  auto out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  if (a->IsContiguous() && b->IsContiguous() && a->Dims() == b->Dims()) {
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[idx]);
    }
    return output;
  }

  // Strided operands or broadcasting: read each element through the layout
  // metadata of its operand.
  StridedIndexer a_cursor(out_dims,
                          BroadcastStrides(out_dims, a->Dims(), a->Strides()));
  StridedIndexer b_cursor(out_dims,
                          BroadcastStrides(out_dims, b->Dims(), b->Strides()));
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    out_ptr[idx] =
        binary_fn(a_ptr[a_cursor.offset()], b_ptr[b_cursor.offset()]);
    a_cursor.Next();
    b_cursor.Next();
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

  CHECK_EQ(static_cast<int64_t>(grad_output->NumElements()), a_num_elements);
  if (a) {
    CHECK_EQ(a_num_elements, static_cast<int64_t>(a->NumElements()));
  }
  if (b) {
    CHECK_EQ(b_num_elements, static_cast<int64_t>(b->NumElements()));
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  grad_a->Fill(0.0);
  grad_b->Fill(0.0);

  auto *grad_a_ptr = static_cast<float *>(grad_a->DataPtr());
  auto *grad_b_ptr = static_cast<float *>(grad_b->DataPtr());
  const auto *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
  const auto *a_ptr = a ? static_cast<const float *>(a->DataPtr()) : nullptr;
  const auto *b_ptr = b ? static_cast<const float *>(b->DataPtr()) : nullptr;

  // `grad_a` and `idx` follow the dense logical order of `a_dims`. `grad_b` is
  // dense in the logical order of `b_dims`, which may broadcast, so it is
  // addressed through dense broadcast strides. Operand values are read through
  // their own possibly strided layouts.
  const auto zero_strides = std::vector<int64_t>(a_dims.size(), 0);
  StridedIndexer grad_cursor(a_dims, grad_output->Strides());
  StridedIndexer a_cursor(
      a_dims,
      a ? BroadcastStrides(a_dims, a->Dims(), a->Strides()) : zero_strides);
  StridedIndexer b_value_cursor(
      a_dims,
      b ? BroadcastStrides(a_dims, b->Dims(), b->Strides()) : zero_strides);
  StridedIndexer b_grad_cursor(
      a_dims, BroadcastStrides(a_dims, b_dims, ComputeStrides(b_dims)));

  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    const float grad = grad_ptr[grad_cursor.offset()];
    const float x = a_ptr ? a_ptr[a_cursor.offset()] : 0.0f;
    const float y = b_ptr ? b_ptr[b_value_cursor.offset()] : 0.0f;

    grad_a_ptr[idx] = grad * fn_a(x, y);
    grad_b_ptr[b_grad_cursor.offset()] += grad * fn_b(x, y);

    grad_cursor.Next();
    a_cursor.Next();
    b_value_cursor.Next();
    b_grad_cursor.Next();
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
