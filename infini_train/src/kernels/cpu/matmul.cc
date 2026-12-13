#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
constexpr int64_t BatchCount(int64_t elements, int64_t rows, int64_t cols) {
  return elements / rows / cols;
}

static_assert(BatchCount(65536LL * 65537 * 6, 2, 3) == 4295032832LL);

using TensorPtr = std::shared_ptr<Tensor>;

DataType MatmulDtype(const Tensor &left, const Tensor &right) {
  CHECK(left.Dtype() == right.Dtype());
  CHECK(left.Dtype() == DataType::kFLOAT32 ||
        left.Dtype() == DataType::kBFLOAT16 ||
        left.Dtype() == DataType::kFLOAT16);
  return left.Dtype();
}

TensorPtr FloatInput(const TensorPtr &input) {
  if (input->Dtype() == DataType::kFLOAT32) return input;
  return std::make_shared<Tensor>(input->Detach()->To(DataType::kFLOAT32));
}

TensorPtr ResultAs(const TensorPtr &result, DataType dtype) {
  if (dtype == DataType::kFLOAT32) return result;
  return std::make_shared<Tensor>(result->To(dtype));
}

struct Matrix {
  const float *data;
  int64_t row_stride;
  int64_t col_stride;

  float operator()(int64_t row, int64_t col) const {
    return data[row * row_stride + col * col_stride];
  }
};

Matrix BatchMatrix(const Tensor &tensor, int64_t batch) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const auto rank = dims.size();
  int64_t offset = 0;
  for (auto axis = rank - 2; axis > 0 && batch; --axis) {
    offset += batch % dims[axis - 1] * strides[axis - 1];
    batch /= dims[axis - 1];
  }
  const auto *data = static_cast<const float *>(tensor.DataPtr());
  return {tensor.NumElements() ? data + offset : data, strides[rank - 2],
          strides.back()};
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
  output[*, m, n] = input[*, m, k] * other[*, k, n]
  */
  // TODO(dcj): support broadcast later
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());
  const auto dtype = MatmulDtype(*input, *other);

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);
  if (!output->NumElements()) return ResultAs(output, dtype);
  const auto left = FloatInput(input);
  const auto right = FloatInput(other);
  const int64_t bs = BatchCount(output->NumElements(), m, n);
  auto *result = static_cast<float *>(output->DataPtr());

  for (int64_t b = 0; b < bs; ++b) {
    const auto lhs = BatchMatrix(*left, b);
    const auto rhs = BatchMatrix(*right, b);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
#ifdef __clang__
#pragma clang loop vectorize(disable)
#endif
        for (int64_t p = 0; p < k; ++p) {
          acc += lhs(i, p) * rhs(p, j);
        }
        result[b * m * n + i * n + j] = acc;
      }
    }
  }
  return ResultAs(output, dtype);
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
  grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */
  const auto &other_dims = other->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());
  CHECK_EQ(input_dims.size(), other_dims.size());
  const auto dtype = MatmulDtype(*other, *grad_output);

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];

  CHECK_EQ(other_dims.back(), n);
  CHECK_EQ(input_dims[input_dims.size() - 2], m);
  CHECK_EQ(input_dims.back(), k);
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);
  if (!grad_input->NumElements() || !n) return ResultAs(grad_input, dtype);
  const auto right = FloatInput(other);
  const auto gradient = FloatInput(grad_output);
  const int64_t bs = BatchCount(grad_input->NumElements(), m, k);
  auto *result = static_cast<float *>(grad_input->DataPtr());

  for (int64_t b = 0; b < bs; ++b) {
    const auto rhs = BatchMatrix(*right, b);
    const auto upstream = BatchMatrix(*gradient, b);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = upstream(i, j);
        for (int64_t p = 0; p < k; ++p) {
          result[b * m * k + i * k + p] += grad * rhs(p, j);
        }
      }
    }
  }
  return ResultAs(grad_input, dtype);
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  /*
  grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */
  const auto &input_dims = input1->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());
  CHECK_EQ(other_dims.size(), input_dims.size());
  const auto dtype = MatmulDtype(*input1, *grad_output);

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);

  CHECK_EQ(other_dims.back(), n);
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  grad_other->Fill(0.0f);
  if (!grad_other->NumElements() || !m) return ResultAs(grad_other, dtype);
  const auto left = FloatInput(input1);
  const auto gradient = FloatInput(grad_output);
  const int64_t bs = BatchCount(grad_other->NumElements(), k, n);
  auto *result = static_cast<float *>(grad_other->DataPtr());

  for (int64_t b = 0; b < bs; ++b) {
    const auto lhs = BatchMatrix(*left, b);
    const auto upstream = BatchMatrix(*gradient, b);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = upstream(i, j);
        for (int64_t p = 0; p < k; ++p) {
          result[b * k * n + p * n + j] += grad * lhs(i, p);
        }
      }
    }
  }
  return ResultAs(grad_other, dtype);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)             \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCPU, kernel_name)

REGISTER_CPU_MATMUL_KERNEL(MatmulForward)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CPU_MATMUL_KERNEL
