#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "infini_train/include/datatype.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::core {

/**
 * Describes how a logically row-major tensor maps to a column-major BLAS
 * GEMM / GemmStridedBatched operand.
 */
struct GemmMatrixLayout {
  bool supported = false;
  // False: memory has inner row-major layout (col_stride == 1, ld ==
  // row_stride). True: memory has transposed/col-major layout (row_stride == 1,
  // ld == col_stride).
  bool mem_transposed = false;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t ld = 1;
  int64_t batch_count = 1;
  int64_t batch_stride = 0;
  FallbackReason fallback_reason = FallbackReason::kNone;
  std::string fallback_detail;
};

/**
 * Analyzes whether a rank >= 2 tensor can be passed directly to strided-batched
 * BLAS GEMM without copying (supporting leading-dim padding, last-2D transpose,
 * size-1 dims, and uniform/zero batch strides).
 */
GemmMatrixLayout AnalyzeBatchedMatrixLayout(const Tensor &tensor);

/**
 * Analyzes whether a rank >= 2 tensor can be flattened over outer dims [0..-2]
 * into a 2D [bs, expected_cols] GEMM operand without copying.
 */
GemmMatrixLayout AnalyzeFlattened2DLayout(const Tensor &tensor,
                                          int64_t expected_cols);

/**
 * Validates and prepares a GEMM operand, recording a Feedback GEMM fast-path
 * event when zero-copy strided/transposed dispatch succeeds, or materializing a
 * contiguous copy via FeedbackManager when unsupported.
 */
std::shared_ptr<Tensor> PrepareGemmOperand(
    const std::shared_ptr<Tensor> &tensor, bool allow_batched,
    int64_t expected_cols_if_flat, const char *op_name, const char *role,
    GemmMatrixLayout *layout_out);

/**
 * Builds column-major GemmParams for computing row-major
 *   C[m_out, n_out] = op_L(L) * op_R(R)
 * with beta = 0 or optional beta.
 */
kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    int64_t m_out, int64_t n_out, int64_t k_dim, DataType input_dtype,
    DataType output_dtype, float alpha = 1.0f, float beta = 0.0f);

/**
 * Executes a batched (or multi-batch-dim strided) matrix multiplication via
 * `{device, "Gemm"}` for row-major `C[m_out, n_out] = op_L(L) * op_R(R)`:
 * - Uses single-call strided batched GEMM when both operands have uniform
 *   batch strides.
 * - Uses multi-batch-dim looping (zero-copy) when both operands have valid
 *   inner 2D layouts and non-negative batch strides with bounded outer loop
 *   iterations.
 * - Falls back to `EnsureContiguous` only for unsupported inner layouts or
 *   excessive outer batch iteration counts.
 */
void ExecuteStridedMatmulGemm(
    const std::shared_ptr<Tensor> &left, bool want_left_trans,
    const std::shared_ptr<Tensor> &right, bool want_right_trans,
    const std::shared_ptr<Tensor> &output, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype,
    const char *op_name, const char *left_role, const char *right_role);

}  // namespace infini_train::core
