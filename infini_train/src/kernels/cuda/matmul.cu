#include <algorithm>
#include <cstdint>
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

struct MatrixLayout {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose logical;
  GemmTranspose logical_transpose;
  int leading_dimension;
  std::vector<int64_t> batch_offsets;
};

std::vector<int64_t> GetBatchOffsets(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const int64_t batch_count = std::accumulate(
      dims.begin(), dims.end() - 2, int64_t{1}, std::multiplies<int64_t>{});
  std::vector<int64_t> offsets(batch_count, 0);
  for (int64_t batch = 0; batch < batch_count; ++batch) {
    int64_t remaining = batch;
    for (int64_t dim = static_cast<int64_t>(dims.size()) - 3; dim >= 0; --dim) {
      offsets[batch] += (remaining % dims[dim]) * strides[dim];
      remaining /= dims[dim];
    }
  }
  return offsets;
}

const void *OffsetPointer(const void *pointer, int64_t offset, DataType dtype) {
  return static_cast<const uint8_t *>(pointer) +
         offset * kDataTypeToSize.at(dtype);
}

void *OffsetPointer(void *pointer, int64_t offset, DataType dtype) {
  return static_cast<uint8_t *>(pointer) + offset * kDataTypeToSize.at(dtype);
}

void RunBatchedGemm(Device device, GemmParams params,
                    const MatrixLayout &a_layout, const MatrixLayout &b_layout,
                    int64_t output_stride) {
  CHECK_EQ(a_layout.batch_offsets.size(), b_layout.batch_offsets.size());
  const auto batch_count = a_layout.batch_offsets.size();
  const auto *base_a = params.A;
  const auto *base_b = params.B;
  auto *base_c = params.C;
  for (size_t batch = 0; batch < batch_count;) {
    size_t run_end = batch + 1;
    int64_t stride_a = 0;
    int64_t stride_b = 0;
    if (run_end < batch_count) {
      stride_a =
          a_layout.batch_offsets[run_end] - a_layout.batch_offsets[batch];
      stride_b =
          b_layout.batch_offsets[run_end] - b_layout.batch_offsets[batch];
      ++run_end;
      while (run_end < batch_count &&
             a_layout.batch_offsets[run_end] -
                     a_layout.batch_offsets[run_end - 1] ==
                 stride_a &&
             b_layout.batch_offsets[run_end] -
                     b_layout.batch_offsets[run_end - 1] ==
                 stride_b) {
        ++run_end;
      }
    }
    const auto run_size = run_end - batch;
    params.A = OffsetPointer(base_a, a_layout.batch_offsets[batch],
                             params.input_dtype);
    params.B = OffsetPointer(base_b, b_layout.batch_offsets[batch],
                             params.input_dtype);
    params.C =
        OffsetPointer(base_c, batch * output_stride, params.output_dtype);
    params.batch_count = static_cast<int>(run_size);
    params.stride_a = run_size > 1 ? stride_a : 0;
    params.stride_b = run_size > 1 ? stride_b : 0;
    params.stride_c = run_size > 1 ? output_stride : 0;
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
    batch = run_end;
  }
}

MatrixLayout GetMatrixLayout(const std::shared_ptr<Tensor> &tensor) {
  CHECK_GE(tensor->Dims().size(), 2);
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const auto rows = dims[dims.size() - 2];
  const auto columns = dims.back();
  const auto row_stride = strides[strides.size() - 2];
  const auto column_stride = strides.back();

  const bool row_major = column_stride == 1 && row_stride >= columns;
  const bool column_major = row_stride == 1 && column_stride >= rows;
  if (!row_major && !column_major) {
    return GetMatrixLayout(tensor->Contiguous());
  }

  auto batch_offsets = GetBatchOffsets(*tensor);
  if (row_major) {
    return MatrixLayout{tensor, GemmTranspose::kTranspose,
                        GemmTranspose::kNoTranspose,
                        static_cast<int>(std::max<int64_t>(row_stride, 1)),
                        std::move(batch_offsets)};
  }
  return MatrixLayout{tensor, GemmTranspose::kNoTranspose,
                      GemmTranspose::kTranspose,
                      static_cast<int>(std::max<int64_t>(column_stride, 1)),
                      std::move(batch_offsets)};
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

  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const auto input_layout = GetMatrixLayout(input);
  const auto other_layout = GetMatrixLayout(other);

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  RunBatchedGemm(device,
                 GemmParams{
                     .trans_a = other_layout.logical_transpose,
                     .trans_b = input_layout.logical_transpose,
                     .m = static_cast<int>(n),
                     .n = static_cast<int>(m),
                     .k = static_cast<int>(k),
                     .A = other_layout.tensor->DataPtr(),
                     .lda = other_layout.leading_dimension,
                     .B = input_layout.tensor->DataPtr(),
                     .ldb = input_layout.leading_dimension,
                     .C = output->DataPtr(),
                     .ldc = static_cast<int>(n),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .input_dtype = dtype,
                     .output_dtype = dtype,
                 },
                 other_layout, input_layout, m * n);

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
  const auto other_layout = GetMatrixLayout(other);
  const auto grad_output_layout = GetMatrixLayout(grad_output_promoted);

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = A.T * B ==> grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*,
  // n, m] C = grad_input.T[*, k, m] A = other.T[*, n, k] B = grad_output.T[*,
  // n, m]
  RunBatchedGemm(device,
                 GemmParams{
                     .trans_a = other_layout.logical,
                     .trans_b = grad_output_layout.logical_transpose,
                     .m = static_cast<int>(k),
                     .n = static_cast<int>(m),
                     .k = static_cast<int>(n),
                     .A = other_layout.tensor->DataPtr(),
                     .lda = other_layout.leading_dimension,
                     .B = grad_output_layout.tensor->DataPtr(),
                     .ldb = grad_output_layout.leading_dimension,
                     .C = grad_input->DataPtr(),
                     .ldc = static_cast<int>(k),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .input_dtype = compute_dtype,
                     .output_dtype = output_dtype,
                 },
                 other_layout, grad_output_layout, m * k);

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
  const auto input_layout = GetMatrixLayout(input1);
  const auto grad_output_layout = GetMatrixLayout(grad_output_promoted);

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  RunBatchedGemm(device,
                 GemmParams{
                     .trans_a = grad_output_layout.logical_transpose,
                     .trans_b = input_layout.logical,
                     .m = static_cast<int>(n),
                     .n = static_cast<int>(k),
                     .k = static_cast<int>(m),
                     .A = grad_output_layout.tensor->DataPtr(),
                     .lda = grad_output_layout.leading_dimension,
                     .B = input_layout.tensor->DataPtr(),
                     .ldb = input_layout.leading_dimension,
                     .C = grad_other->DataPtr(),
                     .ldc = static_cast<int>(n),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .input_dtype = compute_dtype,
                     .output_dtype = output_dtype,
                 },
                 grad_output_layout, input_layout, n * k);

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
