#include "infini_train/include/gemm_planner.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::layout {
namespace {

bool FitsInt(int64_t v) { return v >= 0 && v <= INT_MAX; }

bool IsSupportedGemmDtype(DataType dtype) {
  return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16;
}

}  // namespace

MatrixOperand ClassifyMatrix(const std::vector<int64_t> &sizes,
                             const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  MatrixOperand op;
  const int64_t rank = static_cast<int64_t>(sizes.size());
  if (rank < 2) {
    return op;
  }
  op.rows = sizes[rank - 2];
  op.cols = sizes[rank - 1];
  const int64_t sr = strides[rank - 2];
  const int64_t sc = strides[rank - 1];

  if (op.rows == 0 || op.cols == 0) {
    op.layout = MatrixLayout::kRowMajor;
    op.ld = 1;
  } else if ((sc == 1 || op.cols == 1) && (op.rows == 1 || sr >= op.cols)) {
    op.layout = MatrixLayout::kRowMajor;
    op.ld = op.rows == 1 ? std::max<int64_t>(op.cols, 1) : sr;
  } else if ((sr == 1 || op.rows == 1) && (op.cols == 1 || sc >= op.rows)) {
    op.layout = MatrixLayout::kColMajor;
    op.ld = op.cols == 1 ? std::max<int64_t>(op.rows, 1) : sc;
  } else {
    return MatrixOperand{};
  }
  if (op.ld < 1) {
    return MatrixOperand{};
  }

  // Collapse leading (batch) dimensions; size-1 dims carry no stride.
  int64_t batch = 1;
  int64_t inner_stride = 0;
  int64_t prev_stride = -1;
  int64_t prev_size = 1;
  for (int64_t d = rank - 3; d >= 0; --d) {
    if (sizes[d] == 0) {
      op.batch = 0;
      op.batch_stride = 0;
      return op;
    }
    if (sizes[d] == 1) {
      continue;
    }
    if (prev_stride >= 0) {
      const auto expected = CheckedMul(prev_stride, prev_size);
      if (!expected.has_value() || strides[d] != *expected) {
        return MatrixOperand{};  // irregular batch layout
      }
    } else {
      inner_stride = strides[d];
    }
    prev_stride = strides[d];
    prev_size = sizes[d];
    const auto next_batch = CheckedMul(batch, sizes[d]);
    if (!next_batch.has_value()) {
      return MatrixOperand{};
    }
    batch = *next_batch;
  }
  op.batch = batch;
  op.batch_stride = batch > 1 ? inner_stride : 0;
  if (batch > 1 && op.batch_stride <= 0) {
    return MatrixOperand{};  // broadcast batch: needs an explicit copy
  }
  return op;
}

GemmPlan PlanGemm(const Tensor &a, const Tensor &b, Tensor &c, float alpha,
                  float beta) {
  GemmPlan plan;
  if (!(a.GetDevice() == b.GetDevice()) || !(a.GetDevice() == c.GetDevice())) {
    plan.reason = "A, B, and C must be on the same device";
    return plan;
  }
  if (a.Dtype() != b.Dtype() || !IsSupportedGemmDtype(a.Dtype()) ||
      !IsSupportedGemmDtype(c.Dtype())) {
    plan.reason = "unsupported GEMM dtype combination";
    return plan;
  }
  if (a.Dtype() == DataType::kFLOAT32 && c.Dtype() == DataType::kBFLOAT16) {
    plan.reason = "FP32 inputs to BF16 output GEMM is not supported";
    return plan;
  }
  const MatrixOperand A = ClassifyMatrix(a.Dims(), a.Strides());
  const MatrixOperand B = ClassifyMatrix(b.Dims(), b.Strides());
  const MatrixOperand C = ClassifyMatrix(c.Dims(), c.Strides());
  if (A.layout == MatrixLayout::kNeedPack) {
    plan.reason = "A needs packing";
    return plan;
  }
  if (B.layout == MatrixLayout::kNeedPack) {
    plan.reason = "B needs packing";
    return plan;
  }
  if (C.layout != MatrixLayout::kRowMajor) {
    plan.reason = "C must be row-major with unit column stride";
    return plan;
  }
  const int64_t m = A.rows;
  const int64_t k = A.cols;
  const int64_t n = B.cols;
  if (B.rows != k || C.rows != m || C.cols != n) {
    plan.reason = "shape mismatch";
    return plan;
  }
  if (A.batch != B.batch || A.batch != C.batch) {
    plan.reason = "batch counts must match (broadcast batches need packing)";
    return plan;
  }
  // Reject internally overlapping output layouts (e.g. C.sizes=[2,2,2],
  // C.strides=[1,2,1]) while accepting valid interleaved large-LD layouts
  // where each stride strictly exceeds the span of smaller-stride dims.
  if (HasInternalOverlap(c.Dims(), c.Strides())) {
    plan.reason = "output tensor has overlapping elements across batches/rows";
    return plan;
  }
  if (c.MayOverlap(a) || c.MayOverlap(b)) {
    plan.reason = "output overlaps an input";
    return plan;
  }
  if (m == 0 || n == 0 || A.batch == 0) {
    plan.ok = true;
    plan.is_noop = true;
    return plan;
  }
  if (k == 0) {
    plan.ok = true;
    plan.params.beta = beta;
    if (beta == 1.0f) {
      plan.is_noop = true;
    } else if (beta == 0.0f) {
      plan.zero_output_only = true;
    } else {
      plan.scale_output_only = true;
    }
    return plan;
  }
  for (int64_t v : {m, n, k, A.ld, B.ld, C.ld, A.batch}) {
    if (!FitsInt(v)) {
      plan.reason = "dimension exceeds int range";
      return plan;
    }
  }

  // Row-major C[m,n] = A[m,k] B[k,n]  <=>  column-major C^T = B^T A^T.
  auto &p = plan.params;
  p.trans_a = B.layout == MatrixLayout::kRowMajor
                  ? kernels::GemmTranspose::kNoTranspose
                  : kernels::GemmTranspose::kTranspose;
  p.trans_b = A.layout == MatrixLayout::kRowMajor
                  ? kernels::GemmTranspose::kNoTranspose
                  : kernels::GemmTranspose::kTranspose;
  p.m = static_cast<int>(n);
  p.n = static_cast<int>(m);
  p.k = static_cast<int>(k);
  p.A = b.DataPtr();
  p.lda = static_cast<int>(B.ld);
  p.B = a.DataPtr();
  p.ldb = static_cast<int>(A.ld);
  p.C = c.DataPtr();
  p.ldc = static_cast<int>(C.ld);
  p.alpha = alpha;
  p.beta = beta;
  p.batch_count = static_cast<int>(A.batch);
  p.stride_a = A.batch > 1 ? B.batch_stride : 0;
  p.stride_b = A.batch > 1 ? A.batch_stride : 0;
  p.stride_c = A.batch > 1 ? C.batch_stride : 0;
  p.input_dtype = a.Dtype();
  p.output_dtype = c.Dtype();
  plan.ok = true;
  return plan;
}

bool ExecuteGemm(const Tensor &a, const Tensor &b, Tensor &c, float alpha,
                 float beta, std::string *error) {
  const GemmPlan plan = PlanGemm(a, b, c, alpha, beta);
  if (!plan.ok) {
    if (error != nullptr) {
      *error = plan.reason;
    }
    return false;
  }
  if (plan.is_noop) {
    return true;
  }
  const Device device = c.GetDevice();
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::KeyView key{device.type(), "Gemm"};
  if (!plan.zero_output_only && !plan.scale_output_only &&
      !dispatcher.HasKernel(key)) {
    if (error != nullptr) {
      *error = "Gemm kernel is not registered for this device";
    }
    return false;
  }
  c.CheckWritable("ExecuteGemm");
  core::DeviceGuard guard(device);
  if (plan.zero_output_only || plan.scale_output_only) {
    // C may be stack-owned. Use a shared alias for dispatch, then copy back
    // only the logical elements so padded rows keep their original contents.
    auto result = c.Detach();
    if (plan.zero_output_only) {
      result->Fill(0.0f);
    } else {
      if (result->Dtype() == DataType::kBFLOAT16) {
        result = dispatcher.Call<std::shared_ptr<Tensor>>(
            {device.type(), "Cast"}, result, DataType::kFLOAT32);
      }
      result = dispatcher.Call<std::shared_ptr<Tensor>>(
          {device.type(), "MulScalarForward"}, result, plan.params.beta);
      if (result->Dtype() != c.Dtype()) {
        result = dispatcher.Call<std::shared_ptr<Tensor>>(
            {device.type(), "Cast"}, result, c.Dtype());
      }
      StridedCopy(c, *result);
    }
    return true;
  }
  dispatcher.Call<void>(key, device, plan.params);
  c.BumpVersion();
  return true;
}

}  // namespace infini_train::layout
