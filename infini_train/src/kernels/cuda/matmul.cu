#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {
void BatchGemm(Device device, const MatrixOperand &left,
               const MatrixOperand &right, GemmParams params) {
  const auto &shape = left.tensor->Dims();
  if (shape.size() != 5 || params.batch_count <= 1) return Gemm(device, params);
  const auto &ls = left.tensor->Strides(), &rs = right.tensor->Strides();
  const auto input_width = kDataTypeToSize.at(params.input_dtype);
  const auto output_width = kDataTypeToSize.at(params.output_dtype);
  const auto output_stride = params.stride_c;
  const auto base = params;
  params.batch_count = shape[2];
  if (params.batch_count == 1)
    params.stride_a = params.stride_b = params.stride_c = 0;
  for (int64_t batch = 0; batch < shape[0]; ++batch) {
    for (int64_t head = 0; head < shape[1]; ++head) {
      params.A = static_cast<const char *>(base.A) +
                 (batch * ls[0] + head * ls[1]) * input_width;
      params.B = static_cast<const char *>(base.B) +
                 (batch * rs[0] + head * rs[1]) * input_width;
      params.C = static_cast<char *>(base.C) + (batch * shape[1] + head) *
                                                   shape[2] * output_stride *
                                                   output_width;
      Gemm(device, params);
    }
  }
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

  auto device = input->GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  auto operand_a = Matrix(__func__, other, false, input_dims.size() == 5);
  auto operand_b = Matrix(__func__, input, false, input_dims.size() == 5);
  CHECK(output->IsContiguous()) << __func__;
  BatchGemm(device, operand_a, operand_b,
            GemmParams{
                .trans_a = operand_a.Op(false),
                .trans_b = operand_b.Op(false),
                .m = static_cast<int>(n),
                .n = static_cast<int>(m),
                .k = static_cast<int>(k),
                .A = operand_a.tensor->DataPtr(),
                .lda = operand_a.ld,
                .B = operand_b.tensor->DataPtr(),
                .ldb = operand_b.ld,
                .C = output->DataPtr(),
                .ldc = static_cast<int>(n),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? operand_a.batch_stride : 0,
                .stride_b = bs > 1 ? operand_b.batch_stride : 0,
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
  const int64_t n = other_dims[other_dims.size() - 1];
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

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = A.T * B ==> grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*,
  // n, m] C = grad_input.T[*, k, m] A = other.T[*, n, k] B = grad_output.T[*,
  // n, m]
  auto operand_a = Matrix(__func__, other, false, other_dims.size() == 5);
  auto operand_b =
      Matrix(__func__, grad_output_promoted, false, other_dims.size() == 5);
  CHECK(grad_input->IsContiguous()) << __func__;
  BatchGemm(device, operand_a, operand_b,
            GemmParams{
                .trans_a = operand_a.Op(true),
                .trans_b = operand_b.Op(false),
                .m = static_cast<int>(k),
                .n = static_cast<int>(m),
                .k = static_cast<int>(n),
                .A = operand_a.tensor->DataPtr(),
                .lda = operand_a.ld,
                .B = operand_b.tensor->DataPtr(),
                .ldb = operand_b.ld,
                .C = grad_input->DataPtr(),
                .ldc = static_cast<int>(k),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? operand_a.batch_stride : 0,
                .stride_b = bs > 1 ? operand_b.batch_stride : 0,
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

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  auto operand_a =
      Matrix(__func__, grad_output_promoted, false, other_dims.size() == 5);
  auto operand_b = Matrix(__func__, input1, false, other_dims.size() == 5);
  CHECK(grad_other->IsContiguous()) << __func__;
  BatchGemm(device, operand_a, operand_b,
            GemmParams{
                .trans_a = operand_a.Op(false),
                .trans_b = operand_b.Op(true),
                .m = static_cast<int>(n),
                .n = static_cast<int>(k),
                .k = static_cast<int>(m),
                .A = operand_a.tensor->DataPtr(),
                .lda = operand_a.ld,
                .B = operand_b.tensor->DataPtr(),
                .ldb = operand_b.ld,
                .C = grad_other->DataPtr(),
                .ldc = static_cast<int>(n),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? operand_a.batch_stride : 0,
                .stride_b = bs > 1 ? operand_b.batch_stride : 0,
                .stride_c = bs > 1 ? n * k : 0,
                .input_dtype = compute_dtype,
                .output_dtype = output_dtype,
            });

  return grad_other;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                              \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
