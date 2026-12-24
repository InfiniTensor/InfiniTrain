#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/strided_gemm.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

// Unified strided GEMM executor for MatmulForward / MatmulBackwardInput /
// MatmulBackwardOther.
// Computes col-major C^T[*, m_col, n_col] = op(A)[*, m_col, k_col] *
//                                           op(B)[*, k_col, n_col]
// where C is freshly allocated contiguous with logical row-major shape
// [*, n_col, m_col] (ldc = m_col).
void ExecuteStridedBatchedGemm(
    const Device &device, std::shared_ptr<Tensor> a_tensor,
    bool want_a_row_transpose, std::shared_ptr<Tensor> b_tensor,
    bool want_b_row_transpose, const std::shared_ptr<Tensor> &c_tensor,
    int64_t m_col, int64_t n_col, int64_t k_col, DataType input_dtype,
    DataType output_dtype, const char *op_name) {
  const auto &c_dims = c_tensor->Dims();
  const size_t nbatch = c_dims.size() - 2;
  const int64_t bs = std::accumulate(c_dims.begin(), c_dims.begin() + nbatch,
                                     1LL, std::multiplies<int64_t>{});
  if (bs == 0 || m_col == 0 || n_col == 0) {
    return;
  }
  if (k_col == 0) {
    c_tensor->Fill(0.0f);
    return;
  }
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  CHECK_LE(m_col, kIntMax);
  CHECK_LE(n_col, kIntMax);
  CHECK_LE(k_col, kIntMax);

  // Fast path: both operands contiguous -> exact original single GEMM call.
  if (a_tensor->IsContiguous() && b_tensor->IsContiguous() && bs <= kIntMax) {
    const int64_t a_rows = a_tensor->Dims()[a_tensor->Dims().size() - 2];
    const int64_t a_cols = a_tensor->Dims()[a_tensor->Dims().size() - 1];
    const int64_t b_rows = b_tensor->Dims()[b_tensor->Dims().size() - 2];
    const int64_t b_cols = b_tensor->Dims()[b_tensor->Dims().size() - 1];
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = want_a_row_transpose ? GemmTranspose::kNoTranspose
                                            : GemmTranspose::kTranspose,
            .trans_b = want_b_row_transpose ? GemmTranspose::kNoTranspose
                                            : GemmTranspose::kTranspose,
            .m = static_cast<int>(m_col),
            .n = static_cast<int>(n_col),
            .k = static_cast<int>(k_col),
            .A = a_tensor->DataPtr(),
            .lda = static_cast<int>(a_cols),
            .B = b_tensor->DataPtr(),
            .ldb = static_cast<int>(b_cols),
            .C = c_tensor->DataPtr(),
            .ldc = static_cast<int>(m_col),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(bs),
            .stride_a = bs > 1 ? (a_rows * a_cols) : 0,
            .stride_b = bs > 1 ? (b_rows * b_cols) : 0,
            .stride_c = bs > 1 ? (m_col * n_col) : 0,
            .input_dtype = input_dtype,
            .output_dtype = output_dtype,
        });
    return;
  }

  // Step 1: Validate inner 2D matrix layouts; materialize only operands whose
  // 2D layout is Category 7 (not expressible by BLAS trans + ld).
  auto resolve_2d = [](const std::shared_ptr<Tensor> &t) {
    const auto &d = t->Dims();
    const auto &s = t->Strides();
    return common::Resolve2DMatrixLayout(d[d.size() - 2], d[d.size() - 1],
                                         s[s.size() - 2], s[s.size() - 1]);
  };
  auto a_2d = resolve_2d(a_tensor);
  if (!a_2d.Expressible()) {
    a_tensor = core::EnsureContiguous(a_tensor, op_name,
                                      "gemm_2d_layout_not_expressible");
    a_2d = resolve_2d(a_tensor);
    CHECK(a_2d.Expressible());
  }
  auto b_2d = resolve_2d(b_tensor);
  if (!b_2d.Expressible()) {
    b_tensor = core::EnsureContiguous(b_tensor, op_name,
                                      "gemm_2d_layout_not_expressible");
    b_2d = resolve_2d(b_tensor);
    CHECK(b_2d.Expressible());
  }

  // Step 2: Classify batch dimensions [0 .. nbatch-1].
  auto a_batch =
      common::ResolveBatchLayout(a_tensor->Dims(), a_tensor->Strides());
  auto b_batch =
      common::ResolveBatchLayout(b_tensor->Dims(), b_tensor->Strides());

  if (a_batch.SingleCallCollapsible() && b_batch.SingleCallCollapsible() &&
      bs <= kIntMax) {
    // Categories 1-5: single zero-copy Gemm / StridedBatchedGemm call!
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = a_2d.ResolveColMajorOp(want_a_row_transpose),
            .trans_b = b_2d.ResolveColMajorOp(want_b_row_transpose),
            .m = static_cast<int>(m_col),
            .n = static_cast<int>(n_col),
            .k = static_cast<int>(k_col),
            .A = a_tensor->DataPtr(),
            .lda = a_2d.ld,
            .B = b_tensor->DataPtr(),
            .ldb = b_2d.ld,
            .C = c_tensor->DataPtr(),
            .ldc = static_cast<int>(m_col),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(bs),
            .stride_a = bs > 1 ? a_batch.batch_stride : 0,
            .stride_b = bs > 1 ? b_batch.batch_stride : 0,
            .stride_c = bs > 1 ? (m_col * n_col) : 0,
            .input_dtype = input_dtype,
            .output_dtype = output_dtype,
        });
    return;
  }

  // Category 6: non-collapsible 4D+ batch dims (e.g. Llama/GPT-2 Attention
  // [B, H, T, D] after Transpose(1, 2)). Consult empirical cost model.
  std::vector<int64_t> batch_dims(c_dims.begin(), c_dims.begin() + nbatch);
  size_t copied_bytes = 0;
  if (!a_batch.SingleCallCollapsible()) {
    copied_bytes += a_tensor->SizeInBytes();
  }
  if (!b_batch.SingleCallCollapsible()) {
    copied_bytes += b_tensor->SizeInBytes();
  }
  const auto plan = common::PlanMultiDimBatchedGemm(batch_dims, copied_bytes);

  if (plan.use_outer_loop) {
    const size_t a_elem_bytes = kDataTypeToSize.at(a_tensor->Dtype());
    const size_t b_elem_bytes = kDataTypeToSize.at(b_tensor->Dtype());
    const size_t c_elem_bytes = kDataTypeToSize.at(c_tensor->Dtype());
    const auto *a_base = static_cast<const char *>(a_tensor->DataPtr());
    const auto *b_base = static_cast<const char *>(b_tensor->DataPtr());
    auto *c_base = static_cast<char *>(c_tensor->DataPtr());
    const auto &a_strides = a_tensor->Strides();
    const auto &b_strides = b_tensor->Strides();
    const auto &c_strides = c_tensor->Strides();

    const int bd = plan.batched_dim;
    const int64_t inner_bc = plan.inner_batch_count;
    const int64_t sa_inner = (inner_bc > 1) ? a_strides[bd] : 0;
    const int64_t sb_inner = (inner_bc > 1) ? b_strides[bd] : 0;
    const int64_t sc_inner = (inner_bc > 1) ? c_strides[bd] : 0;
    const auto trans_a = a_2d.ResolveColMajorOp(want_a_row_transpose);
    const auto trans_b = b_2d.ResolveColMajorOp(want_b_row_transpose);

    const size_t n_outer = plan.outer_dim_indices.size();
    std::vector<int64_t> coords(n_outer, 0);
    int64_t a_off = 0;
    int64_t b_off = 0;
    int64_t c_off = 0;

    for (int64_t iter = 0; iter < plan.outer_iters; ++iter) {
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = trans_a,
              .trans_b = trans_b,
              .m = static_cast<int>(m_col),
              .n = static_cast<int>(n_col),
              .k = static_cast<int>(k_col),
              .A = a_base + a_off * static_cast<int64_t>(a_elem_bytes),
              .lda = a_2d.ld,
              .B = b_base + b_off * static_cast<int64_t>(b_elem_bytes),
              .ldb = b_2d.ld,
              .C = c_base + c_off * static_cast<int64_t>(c_elem_bytes),
              .ldc = static_cast<int>(m_col),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(inner_bc),
              .stride_a = sa_inner,
              .stride_b = sb_inner,
              .stride_c = sc_inner,
              .input_dtype = input_dtype,
              .output_dtype = output_dtype,
          });
      for (int oi = static_cast<int>(n_outer) - 1; oi >= 0; --oi) {
        const int dim_idx = plan.outer_dim_indices[oi];
        ++coords[oi];
        a_off += a_strides[dim_idx];
        b_off += b_strides[dim_idx];
        c_off += c_strides[dim_idx];
        if (coords[oi] < batch_dims[dim_idx]) {
          break;
        }
        a_off -= coords[oi] * a_strides[dim_idx];
        b_off -= coords[oi] * b_strides[dim_idx];
        c_off -= coords[oi] * c_strides[dim_idx];
        coords[oi] = 0;
      }
    }
    return;
  }

  // Cost model prefers materializing the non-collapsible operand(s) and
  // issuing a single batched GEMM.
  if (!a_batch.SingleCallCollapsible()) {
    a_tensor = core::EnsureContiguous(a_tensor, op_name,
                                      "matmul_4d_batch_cost_model");
    a_2d = resolve_2d(a_tensor);
    a_batch = common::ResolveBatchLayout(a_tensor->Dims(), a_tensor->Strides());
  }
  if (!b_batch.SingleCallCollapsible()) {
    b_tensor = core::EnsureContiguous(b_tensor, op_name,
                                      "matmul_4d_batch_cost_model");
    b_2d = resolve_2d(b_tensor);
    b_batch = common::ResolveBatchLayout(b_tensor->Dims(), b_tensor->Strides());
  }
  CHECK_LE(bs, kIntMax);
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = a_2d.ResolveColMajorOp(want_a_row_transpose),
          .trans_b = b_2d.ResolveColMajorOp(want_b_row_transpose),
          .m = static_cast<int>(m_col),
          .n = static_cast<int>(n_col),
          .k = static_cast<int>(k_col),
          .A = a_tensor->DataPtr(),
          .lda = a_2d.ld,
          .B = b_tensor->DataPtr(),
          .ldb = b_2d.ld,
          .C = c_tensor->DataPtr(),
          .ldc = static_cast<int>(m_col),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(bs),
          .stride_a = bs > 1 ? a_batch.batch_stride : 0,
          .stride_b = bs > 1 ? b_batch.batch_stride : 0,
          .stride_c = bs > 1 ? (m_col * n_col) : 0,
          .input_dtype = input_dtype,
          .output_dtype = output_dtype,
      });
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

  // col-major: output^T[*, n, m] = other^T[*, n, k] * input^T[*, k, m]
  ExecuteStridedBatchedGemm(input->GetDevice(), other, true, input, true,
                            output, n, m, k, dtype, dtype, "MatmulForward");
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

  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // col-major: grad_input^T[*, k, m] = other[*, k, n] * grad_output^T[*, n, m]
  ExecuteStridedBatchedGemm(grad_output->GetDevice(), other, false,
                            grad_output_promoted, true, grad_input, k, m, n,
                            compute_dtype, output_dtype, "MatmulBackwardInput");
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
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);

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

  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype,
                                             grad_output->GetDevice());

  // col-major: grad_other^T[*, n, k] = grad_output^T[*, n, m] * input[*, m, k]
  ExecuteStridedBatchedGemm(grad_output->GetDevice(), grad_output_promoted,
                            true, input1, false, grad_other, n, k, m,
                            compute_dtype, output_dtype, "MatmulBackwardOther");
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
