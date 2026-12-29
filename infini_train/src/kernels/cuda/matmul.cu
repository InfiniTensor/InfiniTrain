#include <memory>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/cuda/common/launch.h"

namespace infini_train::kernels::cuda {

namespace {
std::shared_ptr<Tensor> TimeMajor(const std::shared_ptr<Tensor> &buffer) {
  const auto &dims = buffer->Dims();
  CHECK(dims.size() == 4 || dims.size() == 5);
  auto strides = buffer->Strides();
  const auto time = dims.size() - 2;
  int64_t step = dims.back();
  for (size_t axis = time; axis-- > 1;) {
    strides[axis] = step;
    step *= dims[axis];
  }
  strides[time] = step;
  return buffer->AsStrided(dims, strides, 0);
}
}  // namespace

template <bool time_major>
std::shared_ptr<Tensor> MatmulForwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &other) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto [m, k, n, bs] =
      CheckedMatmulShape(*input, *other, MatmulOp::kForward, {}, time_major);
  const auto &input_dims = input->Dims();
  CHECK(input->GetDevice().IsCUDA());
  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (!bs && output->NumElements()) output->Fill(0.0f);
  if constexpr (time_major) output = TimeMajor(output);
  if (!bs) return output;

  auto device = input->GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  const char *name = time_major ? "AttentionMatmulForward" : "MatmulForward";
  auto operand_a = Matrix(name, other, false, input_dims.size() == 5);
  auto operand_b = Matrix(name, input, false, input_dims.size() == 5);
  BatchGemm(
      device, operand_a, operand_b,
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
          .ldc = CheckedGemmInt(output->Strides()[output_dims.size() - 2]),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = bs,
          .stride_a = bs > 1 ? operand_a.batch_stride : 0,
          .stride_b = bs > 1 ? operand_b.batch_stride : 0,
          .stride_c = bs > 1 ? m * n : 0,
          .input_dtype = dtype,
          .output_dtype = dtype,
      },
      time_major ? output.get() : nullptr);

  return output;
}

auto MatmulForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &other) {
  return MatmulForwardImpl<false>(input, other);
}
auto AttentionMatmulForward(const std::shared_ptr<Tensor> &input,
                            const std::shared_ptr<Tensor> &other) {
  return MatmulForwardImpl<true>(input, other);
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */

  const auto [m, k, n, bs] = CheckedMatmulShape(
      *other, *grad_output, MatmulOp::kBackwardInput, input_dims);
  CHECK(other->GetDevice().IsCUDA());
  const auto &other_dims = other->Dims();
  auto compute_dtype = other->Dtype();
  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  if (!bs && grad_input->NumElements()) grad_input->Fill(0.0f);
  if (!bs) return grad_input;
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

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
                .batch_count = bs,
                .stride_a = bs > 1 ? operand_a.batch_stride : 0,
                .stride_b = bs > 1 ? operand_b.batch_stride : 0,
                .stride_c = bs > 1 ? m * k : 0,
                .input_dtype = compute_dtype,
                .output_dtype = output_dtype,
            });

  return grad_input;
}

template <bool time_major>
std::shared_ptr<Tensor> MatmulBackwardOtherImpl(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */

  const auto [m, k, n, bs] = CheckedMatmulShape(
      *input1, *grad_output, MatmulOp::kBackwardOther, other_dims, time_major);
  CHECK(input1->GetDevice().IsCUDA());
  auto compute_dtype = input1->Dtype();
  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype,
                                             grad_output->GetDevice());

  if (!bs && grad_other->NumElements()) grad_other->Fill(0.0f);
  if constexpr (time_major) grad_other = TimeMajor(grad_other);
  if (!bs) return grad_other;
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  const char *name =
      time_major ? "AttentionMatmulBackwardOther" : "MatmulBackwardOther";
  auto operand_a =
      Matrix(name, grad_output_promoted, false, other_dims.size() == 5);
  auto operand_b = Matrix(name, input1, false, other_dims.size() == 5);
  BatchGemm(
      device, operand_a, operand_b,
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
          .ldc = CheckedGemmInt(grad_other->Strides()[other_dims.size() - 2]),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = bs,
          .stride_a = bs > 1 ? operand_a.batch_stride : 0,
          .stride_b = bs > 1 ? operand_b.batch_stride : 0,
          .stride_c = bs > 1 ? n * k : 0,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      },
      time_major ? grad_other.get() : nullptr);

  return grad_other;
}

auto MatmulBackwardOther(const std::shared_ptr<Tensor> &lhs,
                         const std::shared_ptr<Tensor> &grad,
                         const std::vector<int64_t> &shape) {
  return MatmulBackwardOtherImpl<false>(lhs, grad, shape);
}
auto AttentionMatmulBackwardOther(const std::shared_ptr<Tensor> &lhs,
                                  const std::shared_ptr<Tensor> &grad,
                                  const std::vector<int64_t> &shape) {
  return MatmulBackwardOtherImpl<true>(lhs, grad, shape);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                              \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)
REGISTER_CUDA_MATMUL_KERNEL(AttentionMatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(AttentionMatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
