#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train::kernels {

enum class GemmTranspose : int {
  kNoTranspose = 0,
  kTranspose = 1,
};

// Check before narrowing to the dimensions accepted by the BLAS entry points.
template <typename Dims>
inline int MatrixBatchCount(const Dims &shape, size_t tail) {
  CHECK_GE(shape.size(), tail);
  const auto end = shape.size() - tail;
  int64_t count = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    CHECK_LE(shape[i], std::numeric_limits<int>::max());
    if (i < end) {
      const auto extent = shape[i];
      if (extent > 0) CHECK_LE(count, std::numeric_limits<int>::max() / extent);
      count *= extent;
    }
  }
  return static_cast<int>(count);
}

// Return the element step of the flattened prefix, or -1 for irregular rows.
// Only check strides that are observable, avoiding unused end-stride overflow.
template <typename TensorType>
inline int64_t FlatStride(const TensorType &tensor, size_t end) {
  const auto &shape = tensor.Dims();
  const auto &strides = tensor.Strides();
  int64_t stride = -1, inner = 1;
  for (size_t i = end; i-- > 0;) {
    if (shape[i] <= 1) continue;
    const auto step = strides[i];
    if (stride < 0) stride = step;
    if (step / inner != stride || step % inner != 0) return -1;
    if (shape[i] > std::numeric_limits<int64_t>::max() / inner) return -1;
    inner *= shape[i];
  }
  return stride;
}

/**
 * Parameter bundle for a single GEMM call:
 *   C = alpha * op(A) * op(B) + beta * C
 *
 * batch_count == 1 describes a non-batched GEMM. batch_count > 1 describes a
 * strided-batched GEMM. When batch_count == 1, stride_a/b/c are unused and must
 * be left at 0.
 */
struct GemmParams {
  GemmTranspose trans_a = GemmTranspose::kNoTranspose;
  GemmTranspose trans_b = GemmTranspose::kNoTranspose;

  int m = 0;  // rows of op(A) and C
  int n = 0;  // cols of op(B) and C
  int k = 0;  // cols of op(A) == rows of op(B)

  const void *A = nullptr;
  int lda = 0;
  const void *B = nullptr;
  int ldb = 0;
  void *C = nullptr;
  int ldc = 0;

  float alpha = 1.0f;
  float beta = 0.0f;

  int batch_count = 1;
  long long stride_a = 0;
  long long stride_b = 0;
  long long stride_c = 0;

  DataType input_dtype;
  DataType output_dtype;
};

}  // namespace infini_train::kernels
