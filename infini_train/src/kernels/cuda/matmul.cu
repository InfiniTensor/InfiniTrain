#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/gemm_layout.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {
// Views the operand as a cuBLAS matrix when its layout allows it and
// materializes it otherwise, so the GEMM never reads a layout it cannot
// describe.
std::shared_ptr<Tensor> PrepareOperand(const std::shared_ptr<Tensor> &tensor,
                                       common::ColMajorOperand *operand) {
  *operand = common::AnalyzeBatchedOperand(*tensor);
  if (operand->supported) {
    return tensor;
  }
  auto dense = tensor->ContiguousCopy();
  *operand = common::AnalyzeBatchedOperand(*dense);
  CHECK(operand->supported) << "a dense operand must always be supported";
  return dense;
}

kernels::GemmTranspose TransposeFlag(const common::ColMajorOperand &operand,
                                     bool want_logical_transpose) {
  return common::NeedsTranspose(operand, want_logical_transpose)
             ? kernels::GemmTranspose::kTranspose
             : kernels::GemmTranspose::kNoTranspose;
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  common::ColMajorOperand input_operand;
  common::ColMajorOperand other_operand;
  auto input_operand_tensor = PrepareOperand(input, &input_operand);
  auto other_operand_tensor = PrepareOperand(other, &other_operand);

  auto device = input->GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a =
              TransposeFlag(other_operand, /*want_logical_transpose=*/true),
          .trans_b =
              TransposeFlag(input_operand, /*want_logical_transpose=*/true),
          .m = static_cast<int>(n),
          .n = static_cast<int>(m),
          .k = static_cast<int>(k),
          .A = other_operand_tensor->DataPtr(),
          .lda = other_operand.ld,
          .B = input_operand_tensor->DataPtr(),
          .ldb = input_operand.ld,
          .C = output->DataPtr(),
          .ldc = static_cast<int>(n),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(bs),
          .stride_a = bs > 1 ? other_operand.batch_stride : 0,
          .stride_b = bs > 1 ? input_operand.batch_stride : 0,
          .stride_c = bs > 1 ? m * n : 0,
          .input_dtype = dtype,
          .output_dtype = dtype,
      });

  return output;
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

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = other->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  common::ColMajorOperand other_operand;
  common::ColMajorOperand grad_operand;
  auto other_operand_tensor = PrepareOperand(other, &other_operand);
  auto grad_operand_tensor =
      PrepareOperand(grad_output_promoted, &grad_operand);

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = grad_input.T[*, k, m]
  // A = other[*, k, n]
  // B = grad_output.T[*, n, m]
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a =
              TransposeFlag(other_operand, /*want_logical_transpose=*/false),
          .trans_b =
              TransposeFlag(grad_operand, /*want_logical_transpose=*/true),
          .m = static_cast<int>(k),
          .n = static_cast<int>(m),
          .k = static_cast<int>(n),
          .A = other_operand_tensor->DataPtr(),
          .lda = other_operand.ld,
          .B = grad_operand_tensor->DataPtr(),
          .ldb = grad_operand.ld,
          .C = grad_input->DataPtr(),
          .ldc = static_cast<int>(k),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(bs),
          .stride_a = bs > 1 ? other_operand.batch_stride : 0,
          .stride_b = bs > 1 ? grad_operand.batch_stride : 0,
          .stride_c = bs > 1 ? m * k : 0,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_input;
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

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);
  CHECK_EQ(input_dims[input_dims.size() - 1],
           other_dims[other_dims.size() - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = input1->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  common::ColMajorOperand input_operand;
  common::ColMajorOperand grad_operand;
  auto input_operand_tensor = PrepareOperand(input1, &input_operand);
  auto grad_operand_tensor =
      PrepareOperand(grad_output_promoted, &grad_operand);

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = grad_other.T[*, n, k]
  // A = grad_output.T[*, n, m]
  // B = input[*, m, k]
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a =
              TransposeFlag(grad_operand, /*want_logical_transpose=*/true),
          .trans_b =
              TransposeFlag(input_operand, /*want_logical_transpose=*/false),
          .m = static_cast<int>(n),
          .n = static_cast<int>(k),
          .k = static_cast<int>(m),
          .A = grad_operand_tensor->DataPtr(),
          .lda = grad_operand.ld,
          .B = input_operand_tensor->DataPtr(),
          .ldb = input_operand.ld,
          .C = grad_other->DataPtr(),
          .ldc = static_cast<int>(n),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(bs),
          .stride_a = bs > 1 ? grad_operand.batch_stride : 0,
          .stride_b = bs > 1 ? input_operand.batch_stride : 0,
          .stride_c = bs > 1 ? n * k : 0,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_other;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
