#pragma once

#include <stddef.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train {
class Device;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::core {

/**
 * Describes how a logically row-major tensor maps to a column-major BLAS
 * GEMM / GemmStridedBatched operand (input or output).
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
 * Hardware-calibrated cost model used by the Adaptive GEMM Layout Planner to
 * compare direct strided/multi-batch GEMM execution against operand/output
 * materialization. Parameters can be overridden via environment variables:
 *   INFINITRAIN_GEMM_LAUNCH_US
 *   INFINITRAIN_GEMM_COPY_BASE_US
 *   INFINITRAIN_GEMM_COPY_BW_GBPS
 */
struct GemmHardwareCostModel {
  double launch_overhead_us = 6.8;
  double copy_base_us = 20.0;
  double copy_bw_gbps = 51.0;

  static const GemmHardwareCostModel &Default();
  // Optional live microbenchmark calibration on the target accelerator device
  // (or triggered automatically when INFINITRAIN_GEMM_AUTOCALIBRATE=1).
  static GemmHardwareCostModel CalibrateOnDevice(Device device);

  double EstimateCopyUs(int64_t bytes) const;
  double EstimateMultiBatchOverheadUs(int64_t num_calls) const;
};

struct GemmPlanCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  size_t cached_entries = 0;
};

GemmPlanCacheStats GetGemmPlanCacheStats();
void ClearGemmPlanCache();

enum class GemmExecutionStrategy : uint8_t {
  kSingleBatchedGemm = 0,
  kMultiBatchStridedGemm = 1,
  kMaterializeAndBatchedGemm = 2,
};

struct GemmPlanDecision {
  GemmExecutionStrategy strategy = GemmExecutionStrategy::kSingleBatchedGemm;
  int64_t num_calls = 1;
  int64_t gemm_batch_count = 1;
  double estimated_direct_us = 0.0;
  double estimated_materialize_us = 0.0;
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
 * Checks whether `strides` is a compact, non-broadcast permutation of `dims`
 * whose inner 2D matrix layout is supported directly by BLAS GEMM (either
 * row-major with col_stride == 1 or col-major with row_stride == 1).
 */
bool IsCompactPermutedGemmOutputLayout(const std::vector<int64_t> &dims,
                                       const std::vector<int64_t> &strides);

/**
 * Allocates compact backing storage laid out in physical (sorted-stride) order
 * and returns a zero-copy strided view with logical shape `dims` and `strides`.
 * Requires `IsCompactPermutedGemmOutputLayout(dims, strides)` to be true.
 */
std::shared_ptr<Tensor> AllocateStridedGemmOutput(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    DataType dtype, Device device);

/**
 * Builds the logical strides of a tensor whose physical memory is contiguous in
 * the permuted order `physical_perm` (e.g., for logical [B, H, T, D] stored
 * physically as [B, T, H, D], `physical_perm = {0, 2, 1, 3}`).
 */
std::vector<int64_t> ComputePermutedLayoutStrides(
    const std::vector<int64_t> &logical_dims,
    const std::vector<int64_t> &physical_perm);

/**
 * Derives compact permuted strides for `dims` matching the descending stride
 * ordering of `src_strides` (even when `src_strides` has slicing gaps, such as
 * a QKV Split view). Returns an empty vector if `src_strides` is already
 * contiguous, contains non-positive strides on non-singleton dims, or yields
 * an inner 2D layout unsupported by BLAS GEMM.
 */
std::vector<int64_t> ComputeCompactLayoutMatchingOrder(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &src_strides);

/**
 * Adaptive cost-model query: returns true when executing Attention Q@K^T and
 * P@V directly in strided/output-layout-aware mode (avoiding Q and Y
 * transposes) has lower estimated cost than materializing Q/Y and folding GQA
 * repeat groups into the sequence axis.
 */
bool ShouldUseDirectStridedAttention(int64_t batch_size, int64_t num_kv_heads,
                                     int64_t n_rep, int64_t seq_q,
                                     int64_t seq_k, int64_t head_dim,
                                     DataType dtype);

/**
 * General cost-aware Matmul / BMM execution planner: evaluates direct single-
 * batched GEMM, multi-batch strided GEMM, and selective materialization using
 * the hardware-calibrated cost model and bounded execution plan cache.
 */
GemmPlanDecision PlanMatmulExecution(const Tensor &left, const Tensor &right,
                                     const std::vector<int64_t> &out_dims,
                                     const std::vector<int64_t> &out_strides,
                                     DataType output_dtype);

/**
 * Adaptive cost-model query: returns true when writing GEMM output directly
 * into a strided permuted layout `target_strides` has lower estimated cost than
 * writing a contiguous output and subsequently transposing it.
 */
bool ShouldUseStridedGemmOutput(const Tensor &left, const Tensor &right,
                                const std::vector<int64_t> &out_dims,
                                const std::vector<int64_t> &out_strides,
                                DataType output_dtype);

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
 * with contiguous row-major output C (ldc = n_out, stride_c = m_out * n_out).
 */
kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    int64_t m_out, int64_t n_out, int64_t k_dim, DataType input_dtype,
    DataType output_dtype, float alpha = 1.0f, float beta = 0.0f);

/**
 * Output-layout-aware overload of `BuildColMajorGemmParams`: supports arbitrary
 * strided output `out_layout` (both row-major with custom `ldc >= n_out` and
 * col-major/transposed output with `ldc >= m_out`, plus custom `batch_stride`).
 */
kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    const GemmMatrixLayout &out_layout, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype,
    float alpha = 1.0f, float beta = 0.0f);

/**
 * Executes a batched (or multi-batch-dim strided) matrix multiplication via
 * `{device, "Gemm"}` for row-major `C[m_out, n_out] = op_L(L) * op_R(R)`,
 * supporting both strided inputs AND strided outputs via the Adaptive GEMM
 * Layout Planner:
 * - Uses single-call strided batched GEMM when operands & output share uniform
 *   batch strides.
 * - Uses coalesced multi-batch-dim strided GEMM (zero-copy) when the cost model
 *   predicts lower total latency than materialization.
 * - Selectively materializes non-uniform operands when single-call batched GEMM
 *   is cheaper than multi-batch host dispatch.
 */
void ExecuteStridedMatmulGemm(
    const std::shared_ptr<Tensor> &left, bool want_left_trans,
    const std::shared_ptr<Tensor> &right, bool want_right_trans,
    const std::shared_ptr<Tensor> &output, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype,
    const char *op_name, const char *left_role, const char *right_role);

}  // namespace infini_train::core
