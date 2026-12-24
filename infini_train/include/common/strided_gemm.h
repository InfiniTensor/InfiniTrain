#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::common {

// Classification of a 2D logical matrix (rows, cols) with element strides
// (s_row, s_col) for direct consumption by column-major BLAS GEMM.
enum class Matrix2DLayoutKind : int {
  kContiguous = 0,      // Category 1: row-major contiguous
  kTransposed = 1,      // Category 2: col-major contiguous (last-2 dims swapped)
  kStridedLD = 2,       // Category 3: sliced/padded leading dimension
  kNotExpressible = 3,  // Category 7: requires explicit Contiguous() fallback
};

struct Matrix2DLayout {
  Matrix2DLayoutKind kind = Matrix2DLayoutKind::kNotExpressible;
  // false => memory stores row-major X (i.e. col-major X^T of shape cols x rows)
  // true  => memory stores col-major X (of shape rows x cols)
  bool is_col_major = false;
  int ld = 0;

  bool Expressible() const {
    return kind != Matrix2DLayoutKind::kNotExpressible;
  }

  // Given a logical row-major matrix X[rows, cols], returns the column-major
  // BLAS op flag needed to produce:
  //   want_row_major_transpose == true  -> col-major X^T [cols, rows]
  //   want_row_major_transpose == false -> col-major X   [rows, cols]
  kernels::GemmTranspose ResolveColMajorOp(
      bool want_row_major_transpose) const {
    if (!is_col_major) {
      return want_row_major_transpose ? kernels::GemmTranspose::kNoTranspose
                                      : kernels::GemmTranspose::kTranspose;
    }
    return want_row_major_transpose ? kernels::GemmTranspose::kTranspose
                                    : kernels::GemmTranspose::kNoTranspose;
  }
};

// Strictly validates whether a 2D logical matrix (rows, cols) with strides
// (s_row, s_col) can be passed directly to column-major BLAS GEMM without copy.
inline Matrix2DLayout Resolve2DMatrixLayout(int64_t rows, int64_t cols,
                                            int64_t s_row, int64_t s_col) {
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  Matrix2DLayout res;
  if (rows < 0 || cols < 0 || s_row < 0 || s_col < 0) {
    return res;  // kNotExpressible
  }
  if (rows > kIntMax || cols > kIntMax) {
    return res;
  }
  if (rows == 0 || cols == 0) {
    res.kind = Matrix2DLayoutKind::kContiguous;
    res.is_col_major = false;
    res.ld = 1;
    return res;
  }
  if (rows == 1 && cols == 1) {
    res.kind = Matrix2DLayoutKind::kContiguous;
    res.is_col_major = false;
    res.ld = 1;
    return res;
  }
  if (rows == 1) {
    // 1 x cols row vector.
    if (s_col == 1) {
      res.kind = Matrix2DLayoutKind::kContiguous;
      res.is_col_major = false;
      res.ld = static_cast<int>(cols);
      return res;
    }
    if (s_col > 1 && s_col <= kIntMax) {
      // Col-major (1 x cols) has element (0, j) at j * ld with ld = s_col >= 1.
      res.kind = Matrix2DLayoutKind::kStridedLD;
      res.is_col_major = true;
      res.ld = static_cast<int>(s_col);
      return res;
    }
    // s_col == 0 (broadcast across cols) or overflow: invalid for BLAS ld >= 1.
    return res;
  }
  if (cols == 1) {
    // rows x 1 column vector.
    if (s_row == 1) {
      res.kind = Matrix2DLayoutKind::kContiguous;
      res.is_col_major = false;
      res.ld = 1;
      return res;
    }
    if (s_row > 1 && s_row <= kIntMax) {
      // Row-major (rows x 1) has element (i, 0) at i * ld with ld = s_row >= 1.
      res.kind = Matrix2DLayoutKind::kStridedLD;
      res.is_col_major = false;
      res.ld = static_cast<int>(s_row);
      return res;
    }
    // s_row == 0 (broadcast across rows) or overflow.
    return res;
  }

  // General case: rows > 1 && cols > 1.
  // Prefer row-major when inner stride == 1 and outer stride >= cols (no row
  // overlap).
  if (s_col == 1 && s_row >= cols && s_row <= kIntMax) {
    res.kind = (s_row == cols) ? Matrix2DLayoutKind::kContiguous
                               : Matrix2DLayoutKind::kStridedLD;
    res.is_col_major = false;
    res.ld = static_cast<int>(s_row);
    return res;
  }
  // Col-major (transposed last-2 dims) when row stride == 1 and col stride >=
  // rows (no col overlap).
  if (s_row == 1 && s_col >= rows && s_col <= kIntMax) {
    res.kind = (s_col == rows) ? Matrix2DLayoutKind::kTransposed
                               : Matrix2DLayoutKind::kStridedLD;
    res.is_col_major = true;
    res.ld = static_cast<int>(s_col);
    return res;
  }

  // Both strides > 1, internal zero stride, overlapping rows/cols, or ld >
  // INT_MAX -> Category 7: must materialize via Contiguous().
  return res;
}

// Collapses leading dims [0 .. ndim-2] of a Linear input/grad_output tensor
// into a single 2D matrix (bs, last_dim) if all non-unit leading dims have a
// consistent linear row stride.
inline Matrix2DLayout ResolveLinearMatrix2D(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides) {
  Matrix2DLayout fail;
  if (dims.size() < 2 || dims.size() != strides.size()) {
    return fail;
  }
  const int64_t cols = dims.back();
  const int64_t s_col = strides.back();
  int64_t bs = 1;
  int64_t s_row = 0;
  bool have_non_unit = false;
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    const int64_t d = dims[i];
    const int64_t s = strides[i];
    if (d == 0) {
      return Resolve2DMatrixLayout(0, cols, 0, s_col);
    }
    if (s < 0) {
      return fail;
    }
    if (d == 1) {
      continue;
    }
    if (!have_non_unit) {
      s_row = s;
      bs = d;
      have_non_unit = true;
    } else {
      const __int128 expected = static_cast<__int128>(s_row) * bs;
      if (static_cast<__int128>(s) != expected) {
        return fail;  // Leading batch dims are non-collapsible.
      }
      const __int128 next_bs = static_cast<__int128>(bs) * d;
      if (next_bs > std::numeric_limits<int>::max()) {
        return fail;
      }
      bs = static_cast<int64_t>(next_bs);
    }
  }
  return Resolve2DMatrixLayout(bs, cols, have_non_unit ? s_row : cols, s_col);
}

enum class BatchLayoutKind : int {
  kEmpty = 0,             // At least one batch dim is 0
  kSingle = 1,            // batch_count == 1, stride == 0
  kRegularBatched = 2,    // Category 4: single strided batched GEMM (stride > 0)
  kBroadcastBatched = 3,  // Category 5: single strided batched GEMM (stride == 0)
  kMultiDimBatched = 4,   // Category 6: non-collapsible 4D+ batch dims
};

struct BatchLayout {
  BatchLayoutKind kind = BatchLayoutKind::kSingle;
  int64_t total_batches = 1;
  int64_t batch_stride = 0;

  bool SingleCallCollapsible() const {
    return kind == BatchLayoutKind::kSingle ||
           kind == BatchLayoutKind::kRegularBatched ||
           kind == BatchLayoutKind::kBroadcastBatched;
  }
};

// Classifies batch dims [0 .. ndim-3] of a Matmul/BMM operand.
inline BatchLayout ResolveBatchLayout(const std::vector<int64_t> &dims,
                                      const std::vector<int64_t> &strides) {
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  BatchLayout res;
  if (dims.size() <= 2) {
    res.kind = BatchLayoutKind::kSingle;
    res.total_batches = 1;
    res.batch_stride = 0;
    return res;
  }
  const size_t nbatch = dims.size() - 2;
  int64_t total = 1;
  bool any_zero = false;
  std::vector<int64_t> nz_dims;
  std::vector<int64_t> nz_strides;
  for (size_t i = 0; i < nbatch; ++i) {
    if (dims[i] == 0) {
      any_zero = true;
    }
    if (dims[i] > 1) {
      nz_dims.push_back(dims[i]);
      nz_strides.push_back(strides[i]);
    }
    if (!any_zero) {
      const __int128 prod = static_cast<__int128>(total) * dims[i];
      total = (prod > std::numeric_limits<int64_t>::max())
                  ? std::numeric_limits<int64_t>::max()
                  : static_cast<int64_t>(prod);
    }
  }
  if (any_zero) {
    res.kind = BatchLayoutKind::kEmpty;
    res.total_batches = 0;
    res.batch_stride = 0;
    return res;
  }
  res.total_batches = total;
  if (nz_dims.empty()) {
    res.kind = BatchLayoutKind::kSingle;
    res.batch_stride = 0;
    return res;
  }
  if (total > kIntMax) {
    res.kind = BatchLayoutKind::kMultiDimBatched;
    return res;
  }

  bool all_zero_stride = true;
  for (int64_t s : nz_strides) {
    if (s < 0) {
      res.kind = BatchLayoutKind::kMultiDimBatched;
      return res;
    }
    if (s != 0) {
      all_zero_stride = false;
    }
  }
  if (all_zero_stride) {
    res.kind = BatchLayoutKind::kBroadcastBatched;
    res.batch_stride = 0;
    return res;
  }

  // Check if all non-unit batch dims collapse to a single linear batch stride.
  int64_t cur_stride = nz_strides.back();
  int64_t cur_prod = nz_dims.back();
  bool collapsible = true;
  for (int i = static_cast<int>(nz_dims.size()) - 2; i >= 0; --i) {
    const __int128 expected = static_cast<__int128>(cur_stride) * cur_prod;
    if (static_cast<__int128>(nz_strides[i]) != expected) {
      collapsible = false;
      break;
    }
    cur_prod *= nz_dims[i];
  }
  if (collapsible) {
    res.kind = BatchLayoutKind::kRegularBatched;
    res.batch_stride = cur_stride;
    return res;
  }

  res.kind = BatchLayoutKind::kMultiDimBatched;
  return res;
}

// Empirical Mars X203 cost-model decision for Category 6 (non-collapsible 4D+
// batch dims, e.g. Llama/GPT-2 Attention [B, H, T, D] after Transpose(1, 2)):
//   - Always choose the LARGEST batch dimension as the inner cuBLAS
//     `batch_count` (Scheme C: loop over min(B, H) instead of naive loopB),
//     minimizing BLAS launch count.
//   - Use zero-copy outer-loop GEMM when outer_iters == 1 OR when
//     outer_iters <= 64 and the avoided copy bytes >= outer_iters * 512 KiB
//     (empirically validated across BS=1/8/16/32/80 for Llama BF16/FP32 and
//     GPT-2 BF16; 30/30 optimal crossover).
struct MultiDimBatchPlan {
  bool use_outer_loop = false;
  int batched_dim = -1;
  int64_t inner_batch_count = 1;
  int64_t outer_iters = 1;
  std::vector<int> outer_dim_indices;
};

inline MultiDimBatchPlan PlanMultiDimBatchedGemm(
    const std::vector<int64_t> &batch_dims,
    size_t copied_bytes_if_materialized) {
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  constexpr int64_t kMaxOuterIters = 64;
  // Default threshold empirically validated on Mars X203 (ARM host + HPCC
  // cu-bridge) across BS=80, Seq=64 GPT-2 (225.97 ms @ 512 KiB vs 237.18 ms
  // always-materialize) and Llama-3.2-1B (633.79 ms @ 512 KiB vs 646.87 ms
  // always-materialize). Note: this threshold is hardware- and shape-dependent;
  // overridable via INFINITRAIN_GEMM_LOOP_MIN_KIB for other GPUs / seq lengths.
  size_t min_bytes_per_outer_iter = 512ULL * 1024ULL;  // 512 KiB default
  if (const char *env = std::getenv("INFINITRAIN_GEMM_LOOP_MIN_KIB")) {
    size_t kib = 0;
    bool has_digit = false;
    for (const char *p = env; *p >= '0' && *p <= '9'; ++p) {
      has_digit = true;
      kib = kib * 10ULL + static_cast<size_t>(*p - '0');
    }
    if (has_digit) {
      min_bytes_per_outer_iter = kib * 1024ULL;
    }
  }

  MultiDimBatchPlan plan;
  if (batch_dims.empty()) {
    return plan;
  }

  int best_dim = -1;
  int64_t best_size = 0;
  for (int i = 0; i < static_cast<int>(batch_dims.size()); ++i) {
    if (batch_dims[i] <= kIntMax && batch_dims[i] > best_size) {
      best_size = batch_dims[i];
      best_dim = i;
    }
  }
  if (best_dim < 0 || best_size <= 0) {
    return plan;
  }

  int64_t outer = 1;
  std::vector<int> outer_indices;
  for (int i = 0; i < static_cast<int>(batch_dims.size()); ++i) {
    if (i == best_dim) {
      continue;
    }
    if (batch_dims[i] > 1) {
      outer_indices.push_back(i);
      const __int128 prod = static_cast<__int128>(outer) * batch_dims[i];
      if (prod > kMaxOuterIters) {
        outer = kMaxOuterIters + 1;
      } else {
        outer = static_cast<int64_t>(prod);
      }
    }
  }

  plan.batched_dim = best_dim;
  plan.inner_batch_count = best_size;
  plan.outer_iters = outer;
  plan.outer_dim_indices = std::move(outer_indices);
  plan.use_outer_loop =
      (outer == 1) ||
      (outer <= kMaxOuterIters &&
       copied_bytes_if_materialized >=
           static_cast<size_t>(outer) * min_bytes_per_outer_iter);
  return plan;
}

}  // namespace infini_train::common
