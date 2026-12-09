#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct BlasMatrixView {
  std::shared_ptr<Tensor> owner;
  const void *ptr = nullptr;
  GemmTranspose trans = GemmTranspose::kNoTranspose;
  int ld = 1;
  int64_t batch_stride = 0;
};

bool DisableZeroCopyMatmul() {
  static const bool kDisabled = []() {
    const char *env = std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL");
    return env != nullptr && env[0] == '1';
  }();
  // Unified Feedback: global one-click fallback supersedes the operator-local
  // switch so reviewers can force the original contiguous path at runtime.
  return kDisabled ||
         infini_train::utils::StridedFeedback::Instance().ShouldForceFallback();
}

std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &t) {
  if (t == nullptr || t->IsContiguous()) {
    return t;
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {t->GetDevice().type(), "ContiguousForward"}, t);
}

// Prepares a row-major tensor X[*, rows, cols] for column-major cuBLAS.
// If `want_transpose_of_X` is true, cuBLAS needs op(M_col) == X^T (cols x
// rows). If `want_transpose_of_X` is false, cuBLAS needs op(M_col) == X (rows x
// cols).
BlasMatrixView PrepareBlasMatrix(const std::shared_ptr<Tensor> &t, int64_t bs,
                                 bool want_transpose_of_X) {
  const auto &dims = t->Dims();
  const auto &strides = t->Strides();
  const size_t rank = dims.size();
  const int64_t rows = dims[rank - 2];
  const int64_t cols = dims[rank - 1];
  const int64_t s_row = strides[rank - 2];
  const int64_t s_col = strides[rank - 1];

  bool can_direct = !DisableZeroCopyMatmul();
  bool is_row_major = false;
  int64_t ld = 1;

  if (can_direct) {
    if (s_col == 1 && (rows <= 1 || s_row >= cols)) {
      // M_col == X^T (cols x rows), leading dim = s_row (or max(cols, 1) if
      // rows<=1)
      is_row_major = true;
      ld = (rows > 1) ? s_row : std::max<int64_t>(cols, 1);
    } else if (s_row == 1 && (cols <= 1 || s_col >= rows)) {
      // M_col == X (rows x cols), leading dim = s_col (or max(rows, 1) if
      // cols<=1)
      is_row_major = false;
      ld = (cols > 1) ? s_col : std::max<int64_t>(rows, 1);
    } else {
      can_direct = false;
    }
  }

  int64_t batch_stride = 0;
  if (can_direct && bs > 1) {
    bool found_batch_dim = false;
    int64_t expected_stride = 0;
    for (int64_t d = static_cast<int64_t>(rank) - 3; d >= 0; --d) {
      if (dims[d] == 1) {
        continue;
      }
      if (!found_batch_dim) {
        if (strides[d] < 0) {
          can_direct = false;
          break;
        }
        batch_stride = strides[d];
        expected_stride = batch_stride * dims[d];
        found_batch_dim = true;
      } else {
        if (strides[d] != expected_stride) {
          can_direct = false;
          break;
        }
        expected_stride *= dims[d];
      }
    }
  }

  if (can_direct) {
    infini_train::utils::StridedFeedback::Instance().RecordHit("Matmul", dims,
                                                               strides);
    // If is_row_major: M_col == X^T -> need N for X^T, T for X
    // If !is_row_major: M_col == X  -> need T for X^T, N for X
    const bool need_op_t = (is_row_major != want_transpose_of_X);
    return BlasMatrixView{
        .owner = t,
        .ptr = t->DataPtr(),
        .trans =
            need_op_t ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .ld = static_cast<int>(ld),
        .batch_stride = bs > 1 ? batch_stride : 0,
    };
  }

  // Fallback: materialize contiguous row-major copy (M_col == X^T, ld = cols).
  const char *reason =
      (std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL") != nullptr ||
       infini_train::utils::StridedFeedback::Instance().ShouldForceFallback())
          ? "forced_contiguous_fallback"
          : "non_blas_batch_stride";
  infini_train::utils::StridedFeedback::Instance().RecordFallback(
      "Matmul", reason, dims, strides);
  auto c = EnsureContiguous(t);
  return BlasMatrixView{
      .owner = c,
      .ptr = c->DataPtr(),
      .trans = want_transpose_of_X ? GemmTranspose::kNoTranspose
                                   : GemmTranspose::kTranspose,
      .ld = static_cast<int>(std::max<int64_t>(cols, 1)),
      .batch_stride = bs > 1 ? rows * cols : 0,
  };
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

  // cuBLAS is column-major:
  // output^T[*, n, m] = other^T[*, n, k] * input^T[*, k, m]
  auto view_a = PrepareBlasMatrix(other, bs, /*want_transpose_of_X=*/true);
  auto view_b = PrepareBlasMatrix(input, bs, /*want_transpose_of_X=*/true);

  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = view_a.trans,
                                        .trans_b = view_b.trans,
                                        .m = static_cast<int>(n),
                                        .n = static_cast<int>(m),
                                        .k = static_cast<int>(k),
                                        .A = view_a.ptr,
                                        .lda = view_a.ld,
                                        .B = view_b.ptr,
                                        .ldb = view_b.ld,
                                        .C = output->DataPtr(),
                                        .ldc = static_cast<int>(n),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = view_a.batch_stride,
                                        .stride_b = view_b.batch_stride,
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

  auto device = grad_output->GetDevice();

  // cuBLAS is column-major:
  // grad_input^T[*, k, m] = other[*, k, n] * grad_output^T[*, n, m]
  auto view_a = PrepareBlasMatrix(other, bs, /*want_transpose_of_X=*/false);
  auto view_b =
      PrepareBlasMatrix(grad_output_promoted, bs, /*want_transpose_of_X=*/true);

  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = view_a.trans,
                                        .trans_b = view_b.trans,
                                        .m = static_cast<int>(k),
                                        .n = static_cast<int>(m),
                                        .k = static_cast<int>(n),
                                        .A = view_a.ptr,
                                        .lda = view_a.ld,
                                        .B = view_b.ptr,
                                        .ldb = view_b.ld,
                                        .C = grad_input->DataPtr(),
                                        .ldc = static_cast<int>(k),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = view_a.batch_stride,
                                        .stride_b = view_b.batch_stride,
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

  auto device = grad_output->GetDevice();

  // cuBLAS is column-major:
  // grad_other^T[*, n, k] = grad_output^T[*, n, m] * input1[*, m, k]
  auto view_a =
      PrepareBlasMatrix(grad_output_promoted, bs, /*want_transpose_of_X=*/true);
  auto view_b = PrepareBlasMatrix(input1, bs, /*want_transpose_of_X=*/false);

  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = view_a.trans,
                                        .trans_b = view_b.trans,
                                        .m = static_cast<int>(n),
                                        .n = static_cast<int>(k),
                                        .k = static_cast<int>(m),
                                        .A = view_a.ptr,
                                        .lda = view_a.ld,
                                        .B = view_b.ptr,
                                        .ldb = view_b.ld,
                                        .C = grad_other->DataPtr(),
                                        .ldc = static_cast<int>(n),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = view_a.batch_stride,
                                        .stride_b = view_b.batch_stride,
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
