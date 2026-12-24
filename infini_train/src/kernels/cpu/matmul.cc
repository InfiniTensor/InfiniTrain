#include <stddef.h>

#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
// For backward, exchange the matrix axes of an operand while reading it.
std::shared_ptr<Tensor> BatchedMatmul(const Tensor &left, const Tensor &right,
                                      bool transpose_left,
                                      bool transpose_right) {
  const auto &left_dims = left.Dims();
  const auto &right_dims = right.Dims();
  const auto rank = left_dims.size();
  CHECK_GE(rank, 2);
  CHECK_EQ(right_dims.size(), rank);
  CHECK(left.GetDevice() == right.GetDevice());
  CHECK(left.Dtype() == DataType::kFLOAT32 &&
        right.Dtype() == DataType::kFLOAT32)
      << "CPU Matmul requires FP32 operands";
  const auto row_axis = rank - 2;
  const auto col_axis = rank - 1;
  for (size_t axis = 0; axis < row_axis; ++axis) {
    CHECK_EQ(left_dims[axis], right_dims[axis]) << "Batch dims must match";
  }

  const auto left_row = transpose_left ? col_axis : row_axis;
  const auto left_col = transpose_left ? row_axis : col_axis;
  const auto right_row = transpose_right ? col_axis : row_axis;
  const auto right_col = transpose_right ? row_axis : col_axis;
  const int64_t m = left_dims[left_row];
  const int64_t k = left_dims[left_col];
  const int64_t n = right_dims[right_col];
  CHECK_EQ(k, right_dims[right_row]);

  auto output_dims = left_dims;
  output_dims[row_axis] = m;
  output_dims[col_axis] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, left.Dtype(), left.GetDevice());
  if (output->NumElements() == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }

  const auto *left_data = static_cast<const float *>(left.RawDataPtr());
  const auto *right_data = static_cast<const float *>(right.RawDataPtr());
  auto *result = static_cast<float *>(output->DataPtr());
  const auto left_row_stride = left.Strides()[left_row];
  const auto left_col_stride = left.Strides()[left_col];
  const auto right_row_stride = right.Strides()[right_row];
  const auto right_col_stride = right.Strides()[right_col];
  const int64_t batches = static_cast<int64_t>(output->NumElements()) / (m * n);
  for (int64_t batch = 0; batch < batches; ++batch) {
    // Batch axes may themselves be permuted. Map the origin once per matrix.
    const float *a = left_data + left.ElementOffset(batch * m * k);
    const float *b = right_data + right.ElementOffset(batch * k * n);
    for (int64_t i = 0; i < m; ++i) {
      const float *a_row = a + i * left_row_stride;
      for (int64_t j = 0; j < n; ++j) {
        const float *b_col = b + j * right_col_stride;
        float sum = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          sum += a_row[p * left_col_stride] * b_col[p * right_row_stride];
        }
        result[(batch * m + i) * n + j] = sum;
      }
    }
  }
  return output;
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  return BatchedMatmul(*input, *other, /*transpose_left=*/false,
                       /*transpose_right=*/false);
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  auto grad = BatchedMatmul(*grad_output, *other, /*transpose_left=*/false,
                            /*transpose_right=*/true);
  CHECK(grad->Dims() == input_dims);
  return grad;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  auto grad = BatchedMatmul(*input, *grad_output, /*transpose_left=*/true,
                            /*transpose_right=*/false);
  CHECK(grad->Dims() == other_dims);
  return grad;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_MATMUL_KERNEL(MatmulForward)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CPU_MATMUL_KERNEL
