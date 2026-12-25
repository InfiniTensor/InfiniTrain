#pragma once

#include <cstdint>

#include "infini_train/include/tensor.h"

namespace infini_train::common {

// Describes how to read a tensor as a column-major matrix for cuBLAS without
// copying its data.
//
// cuBLAS is column-major, while InfiniTrain tensors are row-major, so a dense
// tensor is already the transpose of the matrix cuBLAS sees. A strided view can
// be read directly as long as one of its two strides is 1, which is exactly the
// "transpose flag + leading dimension" case; every other layout has to be
// materialized first.
struct ColMajorOperand {
  bool supported = false;
  // True when the physical column-major buffer is the transpose of the logical
  // row-major matrix described by the tensor dims.
  bool logical_transposed = false;
  int rows = 0;  // physical rows
  int cols = 0;  // physical columns
  int ld = 0;    // leading dimension of the physical buffer
  // Element distance between consecutive batches. Zero when there is no batch
  // dimension, in which case the caller must pass batch_count == 1.
  long long batch_stride = 0;
};

namespace detail {
inline void FillColMajorOperand(int64_t logical_rows, int64_t logical_cols,
                                int64_t row_stride, int64_t col_stride,
                                ColMajorOperand *operand) {
  // Columns are contiguous: element (r, c) lives at c + r * row_stride, which
  // is a column-major matrix of shape [logical_cols, logical_rows].
  if (row_stride > 0 && (col_stride == 1 || logical_cols == 1) &&
      (logical_cols == 1 || row_stride >= logical_cols)) {
    operand->supported = true;
    operand->logical_transposed = true;
    operand->rows = static_cast<int>(logical_cols);
    operand->cols = static_cast<int>(logical_rows);
    operand->ld = static_cast<int>(row_stride);
    return;
  }

  // Rows are contiguous: element (r, c) lives at r + c * col_stride, which is a
  // column-major matrix of shape [logical_rows, logical_cols].
  if (col_stride > 0 && (row_stride == 1 || logical_rows == 1) &&
      (logical_rows == 1 || col_stride >= logical_rows)) {
    operand->supported = true;
    operand->logical_transposed = false;
    operand->rows = static_cast<int>(logical_rows);
    operand->cols = static_cast<int>(logical_cols);
    operand->ld = static_cast<int>(col_stride);
    return;
  }

  operand->supported = false;
}
}  // namespace detail

// Views the last two dimensions as one matrix and the leading dimensions as a
// dense batch block (Matmul / BMM).
inline ColMajorOperand AnalyzeBatchedOperand(const Tensor &tensor) {
  ColMajorOperand operand;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  if (dims.size() < 2 || strides.size() != dims.size()) {
    return operand;
  }

  const size_t ndim = dims.size();
  // A single batch stride only describes the batch when the leading dimensions
  // form a dense block.
  for (size_t i = 0; i + 3 < ndim; ++i) {
    if (strides[i] != strides[i + 1] * dims[i + 1]) {
      return operand;
    }
  }

  operand.batch_stride =
      ndim >= 3 ? static_cast<long long>(strides[ndim - 3]) : 0;
  detail::FillColMajorOperand(dims[ndim - 2], dims[ndim - 1], strides[ndim - 2],
                              strides[ndim - 1], &operand);
  return operand;
}

// Views every leading dimension as rows and the last dimension as columns
// (Linear). There is no batch dimension, so batch_stride stays 0.
inline ColMajorOperand AnalyzeFlattenedOperand(const Tensor &tensor) {
  ColMajorOperand operand;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  if (dims.size() < 2 || strides.size() != dims.size()) {
    return operand;
  }

  const size_t ndim = dims.size();
  // Rows share one stride only when the leading dimensions form a dense block.
  for (size_t i = 0; i + 2 < ndim; ++i) {
    if (strides[i] != strides[i + 1] * dims[i + 1]) {
      return operand;
    }
  }

  int64_t rows = 1;
  for (size_t i = 0; i + 1 < ndim; ++i) {
    rows *= dims[i];
  }
  detail::FillColMajorOperand(rows, dims[ndim - 1], strides[ndim - 2],
                              strides[ndim - 1], &operand);
  return operand;
}

// True when cuBLAS has to transpose the physical buffer to obtain the wanted
// matrix: `want_logical_transpose` says whether the wanted matrix is the
// transpose of the tensor's logical matrix.
inline bool NeedsTranspose(const ColMajorOperand &operand,
                           bool want_logical_transpose) {
  return operand.logical_transposed != want_logical_transpose;
}

}  // namespace infini_train::common
