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

struct MatrixLayout {
  int leading_dim = 0;
  bool column_major = false;
};

// Linear and BMM share the same matrix legality test. An unused singleton
// stride does not describe a physical step and must not constrain the layout.
inline MatrixLayout MatrixAxes(int64_t rows, int64_t cols, int64_t row_step,
                               int64_t col_step) {
  constexpr auto limit = std::numeric_limits<int>::max();
  if (rows > limit || cols > limit) return {};
  const int64_t width = std::max<int64_t>(1, cols);
  const int64_t height = std::max<int64_t>(1, rows);
  if (rows <= 1) row_step = width;
  if (cols <= 1) col_step = height;
  if ((cols <= 1 || col_step == 1) && row_step >= width && row_step <= limit)
    return {static_cast<int>(row_step), false};
  if ((rows <= 1 || row_step == 1) && col_step >= height && col_step <= limit)
    return {static_cast<int>(col_step), true};
  return {};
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

template <typename TensorType>
inline MatrixLayout GetMatrixLayout(const TensorType &t) {
  const auto &shape = t.Dims();
  const auto &steps = t.Strides();
  const auto n = shape.size();
  if (n < 2) return {};
  return MatrixAxes(shape[n - 2], shape.back(), steps[n - 2], steps.back());
}

template <typename TensorType>
inline MatrixLayout GetLinearLayout(const TensorType &t) {
  const auto &shape = t.Dims();
  if (shape.size() < 2) return {};
  if (!t.NumElements()) return {1, false};
  if (t.IsContiguous() && shape.back() <= std::numeric_limits<int>::max())
    return {static_cast<int>(shape.back()), false};
  const auto rows = static_cast<int64_t>(t.NumElements() / shape.back());
  const auto step = FlatStride(t, shape.size() - 1);
  return MatrixAxes(rows, shape.back(), step, t.Strides().back());
}

inline GemmTranspose ResolveTranspose(const MatrixLayout &layout,
                                      GemmTranspose op) {
  const bool transpose = op == GemmTranspose::kTranspose;
  return transpose != layout.column_major ? GemmTranspose::kTranspose
                                          : GemmTranspose::kNoTranspose;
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
