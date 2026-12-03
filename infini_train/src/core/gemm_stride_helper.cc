#include "infini_train/include/core/gemm_stride_helper.h"

#include <algorithm>
#include <vector>

#include "glog/logging.h"

namespace infini_train::core {

namespace {

bool AnalyzeInner2D(int64_t rows, int64_t cols, int64_t s_row, int64_t s_col,
                    GemmMatrixLayout *layout) {
  layout->rows = rows;
  layout->cols = cols;
  if (rows == 0 || cols == 0) {
    layout->mem_transposed = false;
    layout->ld = 1;
    return true;
  }
  if (s_col == 1 && (rows == 1 || s_row >= cols)) {
    layout->mem_transposed = false;
    layout->ld = (rows == 1) ? std::max<int64_t>(1, cols) : s_row;
    return true;
  }
  if (s_row == 1 && (cols == 1 || s_col >= rows)) {
    layout->mem_transposed = true;
    layout->ld = (cols == 1) ? std::max<int64_t>(1, rows) : s_col;
    return true;
  }
  if ((s_col == 0 && cols > 1) || (s_row == 0 && rows > 1)) {
    layout->fallback_reason = FallbackReason::kBroadcastOrZeroStrideUnsupported;
    layout->fallback_detail =
        "GEMM matrix inner dimensions have broadcast (zero) stride";
  } else {
    layout->fallback_reason = FallbackReason::kBackendUnsupportedLayout;
    layout->fallback_detail =
        "GEMM matrix inner dimensions lack unit stride along rows or cols";
  }
  return false;
}

}  // namespace

GemmMatrixLayout AnalyzeBatchedMatrixLayout(const Tensor &tensor) {
  GemmMatrixLayout layout;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = dims.size();
  if (ndim < 2) {
    layout.fallback_reason = FallbackReason::kRankOrDimExceedsKernelLimit;
    layout.fallback_detail = "GEMM requires rank >= 2 tensor";
    return layout;
  }

  const int64_t rows = dims[ndim - 2];
  const int64_t cols = dims[ndim - 1];
  if (!AnalyzeInner2D(rows, cols, strides[ndim - 2], strides[ndim - 1],
                      &layout)) {
    return layout;
  }

  int64_t batch_count = 1;
  for (size_t d = 0; d + 2 < ndim; ++d) {
    batch_count *= dims[d];
  }
  layout.batch_count = batch_count;
  if (batch_count <= 1) {
    layout.batch_stride = 0;
    layout.supported = true;
    return layout;
  }

  bool found_first = false;
  int64_t batch_stride = 0;
  int64_t expected_stride = 0;
  for (int64_t d = static_cast<int64_t>(ndim) - 3; d >= 0; --d) {
    if (dims[d] == 1) {
      continue;
    }
    const int64_t s = strides[d];
    if (s < 0) {
      layout.fallback_reason = FallbackReason::kBackendUnsupportedLayout;
      layout.fallback_detail = "Negative batch stride unsupported in GEMM";
      return layout;
    }
    if (!found_first) {
      found_first = true;
      batch_stride = s;
      expected_stride = dims[d] * s;
    } else if (batch_stride == 0) {
      if (s != 0) {
        layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
        layout.fallback_detail =
            "Partially broadcast batch dimensions require contiguous copy";
        return layout;
      }
    } else if (s != expected_stride) {
      layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
      layout.fallback_detail =
          "Non-uniform batch strides across batch dimensions";
      return layout;
    } else {
      expected_stride = dims[d] * s;
    }
  }

  layout.batch_stride = batch_stride;
  layout.supported = true;
  return layout;
}

GemmMatrixLayout AnalyzeFlattened2DLayout(const Tensor &tensor,
                                          int64_t expected_cols) {
  GemmMatrixLayout layout;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = dims.size();
  if (ndim < 2) {
    layout.fallback_reason = FallbackReason::kRankOrDimExceedsKernelLimit;
    layout.fallback_detail = "Flattened 2D GEMM requires rank >= 2 tensor";
    return layout;
  }
  CHECK_EQ(dims.back(), expected_cols);

  if (ndim == 2) {
    layout = AnalyzeBatchedMatrixLayout(tensor);
    layout.batch_count = 1;
    layout.batch_stride = 0;
    return layout;
  }

  // Collapse outer dims [0 .. ndim - 2] into row count bs if they form a
  // uniform 2D row stride.
  int64_t bs = 1;
  bool found_outer = false;
  int64_t row_stride = 0;
  int64_t expected_stride = 0;
  for (int64_t d = static_cast<int64_t>(ndim) - 2; d >= 0; --d) {
    bs *= dims[d];
    if (dims[d] == 1) {
      continue;
    }
    const int64_t s = strides[d];
    if (!found_outer) {
      found_outer = true;
      row_stride = s;
      expected_stride = dims[d] * s;
    } else if (s != expected_stride) {
      layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
      layout.fallback_detail =
          "Outer dimensions cannot be collapsed with uniform row stride";
      return layout;
    } else {
      expected_stride = dims[d] * s;
    }
  }
  if (!found_outer) {
    row_stride = strides[ndim - 2];
  }

  if (!AnalyzeInner2D(bs, expected_cols, row_stride, strides.back(), &layout)) {
    return layout;
  }
  layout.batch_count = 1;
  layout.batch_stride = 0;
  layout.supported = true;
  return layout;
}

std::shared_ptr<Tensor> PrepareGemmOperand(
    const std::shared_ptr<Tensor> &tensor, bool allow_batched,
    int64_t expected_cols_if_flat, const char *op_name, const char *role,
    GemmMatrixLayout *layout_out) {
  CHECK(tensor != nullptr);
  GemmMatrixLayout layout = allow_batched
                                ? AnalyzeBatchedMatrixLayout(*tensor)
                                : AnalyzeFlattened2DLayout(*tensor,
                                                           expected_cols_if_flat);
  if (layout.supported) {
    if (!tensor->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, tensor->GetDevice().type(), *tensor, role,
          layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                : "GEMM zero-copy strided view");
    }
    *layout_out = layout;
    return tensor;
  }

  auto contig = FeedbackManager::Instance().EnsureContiguous(
      tensor, op_name, role, layout.fallback_reason, layout.fallback_detail);
  *layout_out = allow_batched
                    ? AnalyzeBatchedMatrixLayout(*contig)
                    : AnalyzeFlattened2DLayout(*contig, expected_cols_if_flat);
  CHECK(layout_out->supported);
  return contig;
}

kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    int64_t m_out, int64_t n_out, int64_t k_dim, DataType input_dtype,
    DataType output_dtype, float alpha, float beta) {
  const auto trans_a = (right_layout.mem_transposed != want_right_trans)
                           ? kernels::GemmTranspose::kTranspose
                           : kernels::GemmTranspose::kNoTranspose;
  const auto trans_b = (left_layout.mem_transposed != want_left_trans)
                           ? kernels::GemmTranspose::kTranspose
                           : kernels::GemmTranspose::kNoTranspose;
  const int64_t batch_count = left_layout.batch_count;
  return kernels::GemmParams{
      .trans_a = trans_a,
      .trans_b = trans_b,
      .m = static_cast<int>(n_out),
      .n = static_cast<int>(m_out),
      .k = static_cast<int>(k_dim),
      .A = right_ptr,
      .lda = static_cast<int>(right_layout.ld),
      .B = left_ptr,
      .ldb = static_cast<int>(left_layout.ld),
      .C = out_ptr,
      .ldc = static_cast<int>(std::max<int64_t>(1, n_out)),
      .alpha = alpha,
      .beta = beta,
      .batch_count = static_cast<int>(batch_count),
      .stride_a = batch_count > 1 ? right_layout.batch_stride : 0,
      .stride_b = batch_count > 1 ? left_layout.batch_stride : 0,
      .stride_c = batch_count > 1 ? (m_out * n_out) : 0,
      .input_dtype = input_dtype,
      .output_dtype = output_dtype,
  };
}

}  // namespace infini_train::core
