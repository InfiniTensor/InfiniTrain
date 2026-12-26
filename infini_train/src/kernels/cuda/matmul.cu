#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {

std::shared_ptr<Tensor> MatmulImpl(const std::shared_ptr<Tensor> &lhs,
                                   const std::shared_ptr<Tensor> &rhs,
                                   bool transpose_lhs, bool transpose_rhs,
                                   DataType output_dtype,
                                   const std::string &kernel,
                                   bool swapped_operands = false) {
  const auto &a = lhs->Dims();
  const auto &b = rhs->Dims();
  const auto rank = a.size();
  CHECK_GE(rank, 2);
  CHECK_EQ(rank, b.size());
  CHECK(lhs->GetDevice() == rhs->GetDevice());
  CHECK(lhs->Dtype() == rhs->Dtype());
  for (size_t axis = 0; axis < rank - 2; ++axis) {
    CHECK_EQ(a[axis], b[axis]) << "Batch dimensions must match";
  }
  const auto m = a[rank - (transpose_lhs ? 1 : 2)];
  const auto k = a[rank - (transpose_lhs ? 2 : 1)];
  CHECK_EQ(k, b[rank - (transpose_rhs ? 1 : 2)]);
  const auto n = b[rank - (transpose_rhs ? 2 : 1)];
  auto output_dims = a;
  output_dims[rank - 2] = m;
  output_dims.back() = n;
  const auto device = lhs->GetDevice();
  auto output = std::make_shared<Tensor>(output_dims, output_dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0);
    return output;
  }
  const auto batches = std::accumulate(a.begin(), a.end() - 2, int64_t{1},
                                       std::multiplies<int64_t>{});
  const auto left = PrepareGemmOperand(lhs, a[rank - 2], a.back(), batches,
                                       false, kernel, swapped_operands ? 1 : 0);
  const auto right =
      PrepareGemmOperand(rhs, b[rank - 2], b.back(), batches, false, kernel,
                         swapped_operands ? 0 : 1);
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = transpose_rhs ? OppositeTranspose(right.transpose)
                                   : right.transpose,
          .trans_b = transpose_lhs ? OppositeTranspose(left.transpose)
                                   : left.transpose,
          .m = GemmDimension(n),
          .n = GemmDimension(m),
          .k = GemmDimension(k),
          .A = right.tensor->DataPtr(),
          .lda = right.leading_dimension,
          .B = left.tensor->DataPtr(),
          .ldb = left.leading_dimension,
          .C = output->DataPtr(),
          .ldc = GemmDimension(n),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = GemmDimension(batches),
          .stride_a = right.batch_stride,
          .stride_b = left.batch_stride,
          .stride_c = batches > 1 ? m * n : 0,
          .input_dtype = lhs->Dtype(),
          .output_dtype = output_dtype,
      });
  return output;
}

DataType GradientDtype(DataType compute_dtype) {
  return compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32
                                              : compute_dtype;
}

}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  return MatmulImpl(input, other, false, false, input->Dtype(),
                    "MatmulForward");
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const auto dtype = other->Dtype();
  auto gradient = grad_output->Dtype() == dtype
                      ? grad_output
                      : std::make_shared<Tensor>(grad_output->To(dtype));
  auto result = MatmulImpl(gradient, other, false, true, GradientDtype(dtype),
                           "MatmulBackwardInput", /*swapped_operands=*/true);
  CHECK(result->Dims() == input_dims);
  return result;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  const auto dtype = input->Dtype();
  auto gradient = grad_output->Dtype() == dtype
                      ? grad_output
                      : std::make_shared<Tensor>(grad_output->To(dtype));
  auto result = MatmulImpl(input, gradient, true, false, GradientDtype(dtype),
                           "MatmulBackwardOther");
  CHECK(result->Dims() == other_dims);
  return result;
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, MatmulForward,
                            MatmulForward, OperandLayout::kGemm,
                            OperandLayout::kGemm)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, MatmulBackwardInput,
                            MatmulBackwardInput, OperandLayout::kGemm,
                            OperandLayout::kGemm)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, MatmulBackwardOther,
                            MatmulBackwardOther, OperandLayout::kGemm,
                            OperandLayout::kGemm)

}  // namespace infini_train::kernels::cuda
