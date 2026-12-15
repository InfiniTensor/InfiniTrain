#include "infini_train/include/core/gemm_stride_helper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::core {

namespace {

constexpr int64_t kMaxMultiBatchGemmCalls = 64;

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

struct MultiBatchGemmPlan {
  bool supported = false;
  GemmMatrixLayout left_inner;
  GemmMatrixLayout right_inner;
  int64_t gemm_batch_count = 1;
  int64_t left_batch_stride = 0;
  int64_t right_batch_stride = 0;
  int64_t out_batch_stride = 0;
  int64_t loop_total = 1;
  std::vector<int64_t> loop_dims;
  std::vector<int64_t> left_loop_strides;
  std::vector<int64_t> right_loop_strides;
  std::vector<int64_t> out_loop_strides;
};

MultiBatchGemmPlan TryPlanMultiBatchGemm(const Tensor &left,
                                         const Tensor &right,
                                         const std::vector<int64_t> &out_dims) {
  MultiBatchGemmPlan plan;
  const auto &l_dims = left.Dims();
  const auto &r_dims = right.Dims();
  const auto &l_strides = left.Strides();
  const auto &r_strides = right.Strides();
  const size_t ndim = l_dims.size();
  if (ndim < 3 || r_dims.size() != ndim || out_dims.size() != ndim) {
    return plan;
  }

  const size_t batch_ndim = ndim - 2;
  for (size_t d = 0; d < batch_ndim; ++d) {
    if (l_dims[d] != r_dims[d] || l_strides[d] < 0 || r_strides[d] < 0) {
      return plan;
    }
  }

  if (!AnalyzeInner2D(l_dims[ndim - 2], l_dims[ndim - 1], l_strides[ndim - 2],
                      l_strides[ndim - 1], &plan.left_inner) ||
      !AnalyzeInner2D(r_dims[ndim - 2], r_dims[ndim - 1], r_strides[ndim - 2],
                      r_strides[ndim - 1], &plan.right_inner)) {
    return plan;
  }

  // Pick the largest batch dimension for native strided-batched GEMM so host
  // loop iterations over the remaining batch dimensions are minimized.
  int64_t best_axis = -1;
  int64_t best_size = 1;
  int64_t total_batch = 1;
  for (size_t d = 0; d < batch_ndim; ++d) {
    total_batch *= l_dims[d];
    if (l_dims[d] > best_size) {
      best_size = l_dims[d];
      best_axis = static_cast<int64_t>(d);
    }
  }
  if (best_axis < 0 || total_batch == 0) {
    return plan;
  }

  const int64_t loop_total = total_batch / best_size;
  if (loop_total > kMaxMultiBatchGemmCalls) {
    return plan;
  }

  const auto out_strides = TensorImpl::ComputeContiguousStrides(out_dims);
  plan.gemm_batch_count = best_size;
  plan.left_batch_stride = l_strides[best_axis];
  plan.right_batch_stride = r_strides[best_axis];
  plan.out_batch_stride = out_strides[best_axis];
  plan.loop_total = loop_total;

  for (size_t d = 0; d < batch_ndim; ++d) {
    if (static_cast<int64_t>(d) == best_axis || l_dims[d] <= 1) {
      continue;
    }
    plan.loop_dims.push_back(l_dims[d]);
    plan.left_loop_strides.push_back(l_strides[d]);
    plan.right_loop_strides.push_back(r_strides[d]);
    plan.out_loop_strides.push_back(out_strides[d]);
  }
  plan.supported = true;
  return plan;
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
  GemmMatrixLayout layout =
      allow_batched ? AnalyzeBatchedMatrixLayout(*tensor)
                    : AnalyzeFlattened2DLayout(*tensor, expected_cols_if_flat);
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

void ExecuteStridedMatmulGemm(
    const std::shared_ptr<Tensor> &left, bool want_left_trans,
    const std::shared_ptr<Tensor> &right, bool want_right_trans,
    const std::shared_ptr<Tensor> &output, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype,
    const char *op_name, const char *left_role, const char *right_role) {
  if (output->NumElements() == 0) {
    return;
  }
  if (k_dim == 0) {
    output->Fill(0.0);
    return;
  }

  const Device device = output->GetDevice();
  const auto l_layout = AnalyzeBatchedMatrixLayout(*left);
  const auto r_layout = AnalyzeBatchedMatrixLayout(*right);
  if (l_layout.supported && r_layout.supported) {
    if (!left->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *left, left_role,
          l_layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                  : "GEMM zero-copy strided view");
    }
    if (!right->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *right, right_role,
          r_layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                  : "GEMM zero-copy strided view");
    }
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        BuildColMajorGemmParams(left->DataPtr(), l_layout, want_left_trans,
                                right->DataPtr(), r_layout, want_right_trans,
                                output->DataPtr(), m_out, n_out, k_dim,
                                input_dtype, output_dtype));
    return;
  }

  const auto plan = TryPlanMultiBatchGemm(*left, *right, output->Dims());
  if (plan.supported) {
    if (!left->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *left, left_role,
          "GEMM multi-batch strided zero-copy view");
    }
    if (!right->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *right, right_role,
          "GEMM multi-batch strided zero-copy view");
    }
    const size_t in_elem_bytes = kDataTypeToSize.at(input_dtype);
    const size_t out_elem_bytes = kDataTypeToSize.at(output_dtype);
    const auto *l_base = static_cast<const uint8_t *>(left->DataPtr());
    const auto *r_base = static_cast<const uint8_t *>(right->DataPtr());
    auto *o_base = static_cast<uint8_t *>(output->DataPtr());

    const size_t loop_rank = plan.loop_dims.size();
    std::vector<int64_t> idx(loop_rank, 0);
    for (int64_t iter = 0; iter < plan.loop_total; ++iter) {
      int64_t l_off = 0;
      int64_t r_off = 0;
      int64_t o_off = 0;
      for (size_t d = 0; d < loop_rank; ++d) {
        l_off += idx[d] * plan.left_loop_strides[d];
        r_off += idx[d] * plan.right_loop_strides[d];
        o_off += idx[d] * plan.out_loop_strides[d];
      }
      auto params = BuildColMajorGemmParams(
          l_base + static_cast<size_t>(l_off) * in_elem_bytes, plan.left_inner,
          want_left_trans, r_base + static_cast<size_t>(r_off) * in_elem_bytes,
          plan.right_inner, want_right_trans,
          o_base + static_cast<size_t>(o_off) * out_elem_bytes, m_out, n_out,
          k_dim, input_dtype, output_dtype);
      params.batch_count = static_cast<int>(plan.gemm_batch_count);
      params.stride_a = plan.gemm_batch_count > 1 ? plan.right_batch_stride : 0;
      params.stride_b = plan.gemm_batch_count > 1 ? plan.left_batch_stride : 0;
      params.stride_c = plan.gemm_batch_count > 1 ? plan.out_batch_stride : 0;
      Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                        params);

      for (int64_t d = static_cast<int64_t>(loop_rank) - 1; d >= 0; --d) {
        if (++idx[d] < plan.loop_dims[d]) {
          break;
        }
        idx[d] = 0;
      }
    }
    return;
  }

  GemmMatrixLayout prep_l_layout;
  GemmMatrixLayout prep_r_layout;
  auto prep_l = PrepareGemmOperand(left, /*allow_batched=*/true, 0, op_name,
                                   left_role, &prep_l_layout);
  auto prep_r = PrepareGemmOperand(right, /*allow_batched=*/true, 0, op_name,
                                   right_role, &prep_r_layout);
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      BuildColMajorGemmParams(prep_l->DataPtr(), prep_l_layout, want_left_trans,
                              prep_r->DataPtr(), prep_r_layout,
                              want_right_trans, output->DataPtr(), m_out, n_out,
                              k_dim, input_dtype, output_dtype));
}

}  // namespace infini_train::core
