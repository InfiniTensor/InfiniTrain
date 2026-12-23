#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::layout {

// How a strided [..., rows, cols] tensor can be handed to a column-major BLAS
// without copying.
enum class MatrixLayout {
  kRowMajor,  // unit column stride: BLAS sees the transpose, op = N
  kColMajor,  // unit row stride (e.g. a transposed view): op = T
  kNeedPack,  // neither: must be materialized first
};

struct MatrixOperand {
  MatrixLayout layout = MatrixLayout::kNeedPack;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t ld = 0;  // BLAS leading dimension (elements)
  int64_t batch = 1;
  int64_t batch_stride = 0;  // elements; 0 when batch == 1
};

// Classifies the two innermost dimensions as a BLAS matrix and collapses all
// leading dimensions into a single uniformly strided batch dimension.
MatrixOperand ClassifyMatrix(const std::vector<int64_t> &sizes,
                             const std::vector<int64_t> &strides);

struct GemmPlan {
  bool ok = false;
  // True when the operation has zero work (empty output or K==0 with beta==1)
  // so BLAS must not be invoked.
  bool is_noop = false;
  // True when K==0 on a nonempty output with beta==0 (requires zeroing C).
  bool zero_output_only = false;
  // True when K==0 on a nonempty output with beta!=0 and beta!=1 (scales C).
  bool scale_output_only = false;
  std::string reason;  // why planning failed (empty when ok)
  kernels::GemmParams params;
};

// Plans C = alpha * A @ B + beta * C for row-major logical tensors
// A[..., m, k], B[..., k, n], C[..., m, n] directly on their strided storage
// (transpose flags, leading dimensions and batch strides), producing the
// column-major GemmParams consumed by the backends' registered "Gemm" kernel
// (e.g. the unmodified {kPrivateUse1, "Gemm"} -> mcblasGemm(StridedBatched)Ex
// on MetaX C550). Validates device equality, supported dtypes, non-overlapping
// output batches (preserving valid interleaved large-LD layouts), single-matrix
// zero strides and positive batched strides.
GemmPlan PlanGemm(const Tensor &a, const Tensor &b, Tensor &c, float alpha,
                  float beta);

// Execute a valid plan, bumping C's version only on a write. Zero-K plans
// need no Gemm kernel. Return false without mutating C if planning fails or
// the ordinary Gemm kernel is unavailable.
bool ExecuteGemm(const Tensor &a, const Tensor &b, Tensor &c, float alpha,
                 float beta, std::string *error = nullptr);

}  // namespace infini_train::layout
