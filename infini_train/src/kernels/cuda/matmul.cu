#include <cstdint>
#include <memory>
#include <vector>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/matrix_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
void RunBatchedGemm(Device device, const MatrixOperand &a,
                    const MatrixOperand &b, GemmParams params) {
  if (a.grouped_batch || b.grouped_batch) {
    const auto &dims = a.tensor->Dims();
    const bool five = dims.size() == 5;
    GroupedBatch batch{five ? dims[1] : 1,
                       dims[dims.size() - 3],
                       a.tensor->Strides()[0],
                       b.tensor->Strides()[0],
                       five ? a.tensor->Strides()[1] : 0,
                       five ? b.tensor->Strides()[1] : 0};
    params.stride_a = a.tensor->Strides()[dims.size() - 3];
    params.stride_b = b.tensor->Strides()[dims.size() - 3];
    Dispatcher::Instance().Call<void>({device.type(), "GroupedGemm"}, device,
                                      params, batch);
  } else {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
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

  const int64_t bs = CheckedProductInt64(input_dims, 0, input_dims.size() - 2,
                                         "CUDA Matmul bs");
  const int batch_count = CheckedInt32(bs, "CUDA Matmul bs");
  const int m_i32 = CheckedInt32(m, "CUDA Matmul m");
  const int n_i32 = CheckedInt32(n, "CUDA Matmul n");
  const int k_i32 = CheckedInt32(k, "CUDA Matmul k");
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  CHECK(dtype == other->Dtype() && input->GetDevice() == other->GetDevice());
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (!output->NumElements()) return output;
  if (!k) {
    output->Fill(0.f);
    return output;
  }
  auto device = input->GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  auto left = PrepareMatrix(other, false, "MatmulForward", 1, true);
  auto right = PrepareMatrix(input, false, "MatmulForward", 0, true);
  RunBatchedGemm(device, left, right,
                 GemmParams{
                     .trans_a = left.Operation(),
                     .trans_b = right.Operation(),
                     .m = n_i32,
                     .n = m_i32,
                     .k = k_i32,
                     .A = left.tensor->DataPtr(),
                     .lda = left.leading,
                     .B = right.tensor->DataPtr(),
                     .ldb = right.leading,
                     .C = output->DataPtr(),
                     .ldc = n_i32,
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = batch_count,
                     .stride_a = bs > 1 ? left.batch_stride : 0,
                     .stride_b = bs > 1 ? right.batch_stride : 0,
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

  const int64_t bs = CheckedProductInt64(
      grad_output_dims, 0, grad_output_dims.size() - 2, "CUDA Matmul bs");
  const int batch_count = CheckedInt32(bs, "CUDA Matmul bs");
  const int m_i32 = CheckedInt32(m, "CUDA Matmul m");
  const int n_i32 = CheckedInt32(n, "CUDA Matmul n");
  const int k_i32 = CheckedInt32(k, "CUDA Matmul k");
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
  if (!grad_input->NumElements()) return grad_input;
  if (!n) {
    grad_input->Fill(0.f);
    return grad_input;
  }

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = A.T * B ==> grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*,
  // n, m] C = grad_input.T[*, k, m] A = other.T[*, n, k] B = grad_output.T[*,
  // n, m]
  auto left = PrepareMatrix(other, false, "MatmulBackwardInput", 0, true);
  auto right = PrepareMatrix(grad_output_promoted, false, "MatmulBackwardInput",
                             1, true);
  RunBatchedGemm(device, left, right,
                 GemmParams{
                     .trans_a = left.Operation(true),
                     .trans_b = right.Operation(),
                     .m = k_i32,
                     .n = m_i32,
                     .k = n_i32,
                     .A = left.tensor->DataPtr(),
                     .lda = left.leading,
                     .B = right.tensor->DataPtr(),
                     .ldb = right.leading,
                     .C = grad_input->DataPtr(),
                     .ldc = k_i32,
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = batch_count,
                     .stride_a = bs > 1 ? left.batch_stride : 0,
                     .stride_b = bs > 1 ? right.batch_stride : 0,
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

  const int64_t bs = CheckedProductInt64(input_dims, 0, input_dims.size() - 2,
                                         "CUDA Matmul bs");
  const int batch_count = CheckedInt32(bs, "CUDA Matmul bs");
  const int m_i32 = CheckedInt32(m, "CUDA Matmul m");
  const int n_i32 = CheckedInt32(n, "CUDA Matmul n");
  const int k_i32 = CheckedInt32(k, "CUDA Matmul k");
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
  if (!grad_other->NumElements()) return grad_other;
  if (!m) {
    grad_other->Fill(0.f);
    return grad_other;
  }

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  auto left = PrepareMatrix(grad_output_promoted, false, "MatmulBackwardOther",
                            1, true);
  auto right = PrepareMatrix(input1, false, "MatmulBackwardOther", 0, true);
  RunBatchedGemm(device, left, right,
                 GemmParams{
                     .trans_a = left.Operation(),
                     .trans_b = right.Operation(true),
                     .m = n_i32,
                     .n = k_i32,
                     .k = m_i32,
                     .A = left.tensor->DataPtr(),
                     .lda = left.leading,
                     .B = right.tensor->DataPtr(),
                     .ldb = right.leading,
                     .C = grad_other->DataPtr(),
                     .ldc = n_i32,
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = batch_count,
                     .stride_a = bs > 1 ? left.batch_stride : 0,
                     .stride_b = bs > 1 ? right.batch_stride : 0,
                     .stride_c = bs > 1 ? n * k : 0,
                     .input_dtype = compute_dtype,
                     .output_dtype = output_dtype,
                 });

  return grad_other;
}

constexpr auto kMatmulCapabilities = DtypeCapabilities(
    true, AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16,
                        DataType::kFLOAT16>());
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name,             \
      infini_train::kernels::cuda::kMatmulCapabilities)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
