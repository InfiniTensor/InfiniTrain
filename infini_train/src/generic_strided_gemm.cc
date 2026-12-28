#include "infini_train/include/generic_strided_gemm.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train {
namespace {

using kernels::GemmParams;
using kernels::GemmTranspose;

bool IsEligibleExternalGemm(Device device, DataType dtype) {
  const auto dev_type = device.type();
  if (dev_type == Device::DeviceType::kCPU ||
      dev_type == Device::DeviceType::kCUDA) {
    return false;
  }
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    return false;
  }
  if (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16) {
    return false;
  }
  return Dispatcher::Instance().HasKernel({dev_type, "Gemm"});
}

bool FitsInt32(int64_t value) {
  return value >= std::numeric_limits<int>::min() &&
         value <= std::numeric_limits<int>::max();
}

DataType ExternalBackwardOutputDtype(DataType compute_dtype) {
  // Matches unmodified InfiniTrain-Backends MACA precision contract.
  return (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32
                                                : compute_dtype;
}

std::shared_ptr<Tensor> EnsureCastToComputeDtype(
    const std::shared_ptr<Tensor> &tensor, DataType compute_dtype) {
  if (tensor->Dtype() == compute_dtype) {
    return tensor;
  }
  return std::make_shared<Tensor>(tensor->To(compute_dtype));
}

// Inspects whether dims[0..ndim-2] with strides[0..ndim-2] can be flattened as
// a single row-major 2D matrix [prod(dims[0..ndim-2]), dims.back()].
std::optional<int64_t> TryFlattenTo2DRowMajorLd(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    int64_t &out_rows, int64_t &out_cols) {
  if (dims.size() < 2) {
    return std::nullopt;
  }
  out_cols = dims.back();
  out_rows = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    out_rows *= dims[i];
  }
  const int64_t row_stride = strides[dims.size() - 2];
  const int64_t col_stride = strides.back();
  const auto layout =
      InspectBlasMatrixLayout(out_rows, out_cols, row_stride, col_stride);
  if (!layout.supported || !layout.is_row_major || !FitsInt32(layout.ld)) {
    return std::nullopt;
  }
  // Verify leading dimensions stack with exact row stride.
  int64_t expected_stride = row_stride * dims[dims.size() - 2];
  for (int64_t i = static_cast<int64_t>(dims.size()) - 3; i >= 0; --i) {
    const size_t idx = static_cast<size_t>(i);
    if (dims[idx] > 1 && strides[idx] != expected_stride) {
      return std::nullopt;
    }
    expected_stride *= dims[idx];
  }
  return layout.ld;
}

bool TryGroupMMerge(const std::vector<int64_t> &left_dims,
                    const std::vector<int64_t> &left_strides,
                    const std::vector<int64_t> &right_dims,
                    const std::vector<int64_t> &right_strides,
                    int64_t &out_batch_count, int64_t &out_merged_m,
                    int64_t &out_stride_l, int64_t &out_stride_r) {
  const size_t ndim = left_dims.size();
  if (ndim < 3 || right_dims.size() != ndim) {
    return false;
  }
  const size_t g_dim = ndim - 3;
  const int64_t g = left_dims[g_dim];
  const int64_t m = left_dims[ndim - 2];
  const int64_t k = left_dims[ndim - 1];
  if (g <= 1 || right_dims[g_dim] != g || right_strides[g_dim] != 0) {
    return false;
  }
  const auto l_layout = InspectBlasMatrixLayout(m, k, left_strides[ndim - 2],
                                                left_strides.back());
  if (!l_layout.supported || !l_layout.is_row_major) {
    return false;
  }
  // Left must stack cleanly across G into a single [G*M, K] matrix.
  if (m > 1 && left_strides[g_dim] != m * l_layout.ld) {
    return false;
  }
  if (m == 1 && left_strides[g_dim] < std::max<int64_t>(k, 1)) {
    return false;
  }

  std::vector<int64_t> outer_dims(left_dims.begin(),
                                  left_dims.begin() + static_cast<long>(g_dim));
  std::vector<int64_t> outer_ls(
      left_strides.begin(), left_strides.begin() + static_cast<long>(g_dim));
  std::vector<int64_t> outer_rs(
      right_strides.begin(), right_strides.begin() + static_cast<long>(g_dim));
  const auto sl = InspectUniformBatchStride(outer_dims, outer_ls);
  const auto sr = InspectUniformBatchStride(outer_dims, outer_rs);
  if (!sl.has_value() || !sr.has_value()) {
    return false;
  }
  int64_t bs = 1;
  for (int64_t d : outer_dims) {
    bs *= d;
  }
  if (!FitsInt32(bs) || !FitsInt32(g * m)) {
    return false;
  }
  out_batch_count = bs;
  out_merged_m = g * m;
  out_stride_l = *sl;
  out_stride_r = *sr;
  return true;
}

void DispatchGemm(Device device, const GemmParams &params) {
  core::DeviceGuard guard(device);
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
}

// Generic row-major batched matmul helper:
//   C[*, M, N] = A[*, M, K] @ B[*, K, N]
// where A, B may be strided/broadcasted and C is always contiguous [*, M, N].
// Uses:
//   1. Single strided-batched Gemm when batch strides are uniform;
//   2. GQA Group-M folding when B has stride 0 on the trailing batch axis;
//   3. Hierarchical loop picking the largest single batch axis for Gemm's
//      batch_count (e.g., QKV-split [B, H, T, D] loops H times with batch=B).
bool LaunchGenericBatchedMatmul(Device device, DataType input_dtype,
                                DataType output_dtype, const void *a_ptr,
                                const std::vector<int64_t> &a_dims,
                                const std::vector<int64_t> &a_strides,
                                const void *b_ptr,
                                const std::vector<int64_t> &b_dims,
                                const std::vector<int64_t> &b_strides,
                                void *c_ptr, const std::vector<int64_t> &c_dims,
                                const std::vector<int64_t> &c_strides,
                                bool swap_output_reduce_dims = false) {
  (void)swap_output_reduce_dims;
  const size_t ndim = a_dims.size();
  if (ndim < 2 || b_dims.size() != ndim || c_dims.size() != ndim) {
    return false;
  }
  const int64_t m = a_dims[ndim - 2];
  const int64_t k = a_dims[ndim - 1];
  const int64_t n = b_dims[ndim - 1];
  if (b_dims[ndim - 2] != k || c_dims[ndim - 2] != m || c_dims[ndim - 1] != n) {
    return false;
  }
  if (!FitsInt32(m) || !FitsInt32(n) || !FitsInt32(k)) {
    return false;
  }
  if (m == 0 || n == 0 || k == 0) {
    return true;
  }
  for (size_t d = 0; d + 2 < ndim; ++d) {
    if (a_dims[d] != b_dims[d] || a_dims[d] != c_dims[d]) {
      return false;
    }
  }

  const auto a_layout =
      InspectBlasMatrixLayout(m, k, a_strides[ndim - 2], a_strides.back());
  const auto b_layout =
      InspectBlasMatrixLayout(k, n, b_strides[ndim - 2], b_strides.back());
  const auto c_layout =
      InspectBlasMatrixLayout(m, n, c_strides[ndim - 2], c_strides.back());
  if (!a_layout.supported || !b_layout.supported || !c_layout.supported ||
      !c_layout.is_row_major) {
    return false;
  }
  if (!FitsInt32(a_layout.ld) || !FitsInt32(b_layout.ld) ||
      !FitsInt32(c_layout.ld)) {
    return false;
  }

  // Column-major mapping: C^T[N, M] = op(B^T)[N, K] * op(A^T)[K, M].
  const GemmTranspose trans_a = b_layout.is_row_major
                                    ? GemmTranspose::kNoTranspose
                                    : GemmTranspose::kTranspose;
  const GemmTranspose trans_b = a_layout.is_row_major
                                    ? GemmTranspose::kNoTranspose
                                    : GemmTranspose::kTranspose;

  const size_t batch_ndim = ndim - 2;
  if (batch_ndim == 0) {
    GemmParams p;
    p.trans_a = trans_a;
    p.trans_b = trans_b;
    p.m = static_cast<int>(n);
    p.n = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.A = b_ptr;
    p.lda = static_cast<int>(b_layout.ld);
    p.B = a_ptr;
    p.ldb = static_cast<int>(a_layout.ld);
    p.C = c_ptr;
    p.ldc = static_cast<int>(c_layout.ld);
    p.alpha = 1.0f;
    p.beta = 0.0f;
    p.batch_count = 1;
    p.input_dtype = input_dtype;
    p.output_dtype = output_dtype;
    DispatchGemm(device, p);
    return true;
  }

  std::vector<int64_t> batch_dims(
      a_dims.begin(), a_dims.begin() + static_cast<long>(batch_ndim));
  std::vector<int64_t> batch_sa(
      a_strides.begin(), a_strides.begin() + static_cast<long>(batch_ndim));
  std::vector<int64_t> batch_sb(
      b_strides.begin(), b_strides.begin() + static_cast<long>(batch_ndim));
  std::vector<int64_t> batch_sc(
      c_strides.begin(), c_strides.begin() + static_cast<long>(batch_ndim));

  int64_t total_batches = 1;
  for (int64_t d : batch_dims) {
    total_batches *= d;
  }
  if (total_batches == 0) {
    return true;
  }

  // Path 1: uniform strided-batched GEMM.
  const auto uni_a = InspectUniformBatchStride(batch_dims, batch_sa);
  const auto uni_b = InspectUniformBatchStride(batch_dims, batch_sb);
  const auto uni_c = InspectUniformBatchStride(batch_dims, batch_sc);
  if (uni_a.has_value() && uni_b.has_value() && uni_c.has_value() &&
      FitsInt32(total_batches)) {
    GemmParams p;
    p.trans_a = trans_a;
    p.trans_b = trans_b;
    p.m = static_cast<int>(n);
    p.n = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.A = b_ptr;
    p.lda = static_cast<int>(b_layout.ld);
    p.B = a_ptr;
    p.ldb = static_cast<int>(a_layout.ld);
    p.C = c_ptr;
    p.ldc = static_cast<int>(c_layout.ld);
    p.alpha = 1.0f;
    p.beta = 0.0f;
    p.batch_count = static_cast<int>(total_batches);
    p.stride_a = total_batches > 1 ? *uni_b : 0;
    p.stride_b = total_batches > 1 ? *uni_a : 0;
    p.stride_c = total_batches > 1 ? *uni_c : 0;
    p.input_dtype = input_dtype;
    p.output_dtype = output_dtype;
    DispatchGemm(device, p);
    return true;
  }

  // Path 2: GQA Group-M folding (right operand broadcasted along trailing batch
  // axis G, left operand row-stackable across (G, M)).
  int64_t fold_bs = 0;
  int64_t fold_m = 0;
  int64_t fold_sa = 0;
  int64_t fold_sb = 0;
  if (TryGroupMMerge(a_dims, a_strides, b_dims, b_strides, fold_bs, fold_m,
                     fold_sa, fold_sb)) {
    const size_t g_dim = ndim - 3;
    const auto fold_sc = InspectUniformBatchStride(
        std::vector<int64_t>(c_dims.begin(),
                             c_dims.begin() + static_cast<long>(g_dim)),
        std::vector<int64_t>(c_strides.begin(),
                             c_strides.begin() + static_cast<long>(g_dim)));
    if (fold_sc.has_value() && c_strides[g_dim] == m * c_layout.ld) {
      GemmParams p;
      p.trans_a = trans_a;
      p.trans_b = GemmTranspose::kNoTranspose;
      p.m = static_cast<int>(n);
      p.n = static_cast<int>(fold_m);
      p.k = static_cast<int>(k);
      p.A = b_ptr;
      p.lda = static_cast<int>(b_layout.ld);
      p.B = a_ptr;
      p.ldb = static_cast<int>(a_layout.ld);
      p.C = c_ptr;
      p.ldc = static_cast<int>(c_layout.ld);
      p.alpha = 1.0f;
      p.beta = 0.0f;
      p.batch_count = static_cast<int>(fold_bs);
      p.stride_a = fold_bs > 1 ? fold_sb : 0;
      p.stride_b = fold_bs > 1 ? fold_sa : 0;
      p.stride_c = fold_bs > 1 ? *fold_sc : 0;
      p.input_dtype = input_dtype;
      p.output_dtype = output_dtype;
      DispatchGemm(device, p);
      return true;
    }
  }

  // Path 3: Hierarchical strided-batched loop selecting the single largest
  // batch axis as Gemm's batch_count dimension.
  size_t best_axis = 0;
  for (size_t d = 1; d < batch_ndim; ++d) {
    if (batch_dims[d] > batch_dims[best_axis]) {
      best_axis = d;
    }
  }
  if (!FitsInt32(batch_dims[best_axis])) {
    return false;
  }

  const size_t in_elem_size = kDataTypeToSize.at(input_dtype);
  const size_t out_elem_size = kDataTypeToSize.at(output_dtype);
  const auto *a_bytes = static_cast<const uint8_t *>(a_ptr);
  const auto *b_bytes = static_cast<const uint8_t *>(b_ptr);
  auto *c_bytes = static_cast<uint8_t *>(c_ptr);

  std::vector<size_t> loop_axes;
  int64_t outer_iters = 1;
  for (size_t d = 0; d < batch_ndim; ++d) {
    if (d != best_axis && batch_dims[d] > 1) {
      loop_axes.push_back(d);
      outer_iters *= batch_dims[d];
    }
  }
  std::vector<int64_t> coord(loop_axes.size(), 0);
  const int best_batch = static_cast<int>(batch_dims[best_axis]);

  for (int64_t iter = 0; iter < outer_iters; ++iter) {
    int64_t a_off = 0;
    int64_t b_off = 0;
    int64_t c_off = 0;
    for (size_t i = 0; i < loop_axes.size(); ++i) {
      const size_t d = loop_axes[i];
      a_off += coord[i] * batch_sa[d];
      b_off += coord[i] * batch_sb[d];
      c_off += coord[i] * batch_sc[d];
    }
    GemmParams p;
    p.trans_a = trans_a;
    p.trans_b = trans_b;
    p.m = static_cast<int>(n);
    p.n = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.A = b_bytes + static_cast<size_t>(b_off) * in_elem_size;
    p.lda = static_cast<int>(b_layout.ld);
    p.B = a_bytes + static_cast<size_t>(a_off) * in_elem_size;
    p.ldb = static_cast<int>(a_layout.ld);
    p.C = c_bytes + static_cast<size_t>(c_off) * out_elem_size;
    p.ldc = static_cast<int>(c_layout.ld);
    p.alpha = 1.0f;
    p.beta = 0.0f;
    p.batch_count = best_batch;
    p.stride_a = best_batch > 1 ? batch_sb[best_axis] : 0;
    p.stride_b = best_batch > 1 ? batch_sa[best_axis] : 0;
    p.stride_c = best_batch > 1 ? batch_sc[best_axis] : 0;
    p.input_dtype = input_dtype;
    p.output_dtype = output_dtype;
    DispatchGemm(device, p);

    for (size_t i = loop_axes.size(); i > 0; --i) {
      const size_t idx = i - 1;
      coord[idx] += 1;
      if (coord[idx] < batch_dims[loop_axes[idx]]) {
        break;
      }
      coord[idx] = 0;
    }
  }
  return true;
}

}  // namespace

std::shared_ptr<Tensor> TryGenericStridedLinearForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    bool transpose, const std::shared_ptr<Tensor> &bias) {
  if (!input || !weight) {
    return nullptr;
  }
  const Device dev = input->GetDevice();
  const DataType dtype = input->Dtype();
  if (!IsEligibleExternalGemm(dev, dtype) || weight->Dtype() != dtype) {
    return nullptr;
  }
  if (weight->Dims().size() != 2 || input->Dims().size() < 2) {
    return nullptr;
  }

  const int64_t in_features = transpose ? weight->Dims()[1] : weight->Dims()[0];
  const int64_t out_features =
      transpose ? weight->Dims()[0] : weight->Dims()[1];
  if (input->Dims().back() != in_features) {
    return nullptr;
  }

  const auto w_layout =
      InspectBlasMatrixLayout(weight->Dims()[0], weight->Dims()[1],
                              weight->Strides()[0], weight->Strides()[1]);
  if (!w_layout.supported || !FitsInt32(w_layout.ld) ||
      !FitsInt32(out_features) || !FitsInt32(in_features)) {
    return nullptr;
  }

  int64_t bs = 0;
  int64_t k = 0;
  const auto in_ld =
      TryFlattenTo2DRowMajorLd(input->Dims(), input->Strides(), bs, k);
  if (!in_ld.has_value() || !FitsInt32(bs)) {
    return nullptr;
  }

  std::vector<int64_t> out_dims = input->Dims();
  out_dims.back() = out_features;

  std::shared_ptr<Tensor> output;
  float beta = 0.0f;
  if (bias) {
    if (bias->Dtype() != dtype || !bias->IsContiguous() ||
        bias->Dims().size() != 1 || bias->Dims()[0] != out_features ||
        !Dispatcher::Instance().HasKernel(
            {dev.type(), "RepeatInterleaveForward"})) {
      return nullptr;
    }
    auto bias_row = bias->AsStrided({1, out_features}, {out_features, 1},
                                    bias->StorageOffset());
    core::DeviceGuard guard(dev);
    auto tiled = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev.type(), "RepeatInterleaveForward"}, bias_row, bs, int64_t{0});
    output = std::make_shared<Tensor>(
        tiled->GetStorage(), tiled->StorageOffset(), out_dims,
        ComputeContiguousStrides(out_dims), dtype);
    beta = 1.0f;
  } else {
    output = std::make_shared<Tensor>(out_dims, dtype, dev);
  }

  // Row-major: output[bs, out] = input[bs, in] @ op(weight)[in, out].
  // Column-major: output^T[out, bs] = op(weight^T)[out, in] @ input^T[in, bs].
  const bool need_trans_a =
      transpose ? w_layout.is_row_major : !w_layout.is_row_major;
  GemmParams p;
  p.trans_a =
      need_trans_a ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  p.trans_b = GemmTranspose::kNoTranspose;
  p.m = static_cast<int>(out_features);
  p.n = static_cast<int>(bs);
  p.k = static_cast<int>(in_features);
  p.A = weight->DataPtr();
  p.lda = static_cast<int>(w_layout.ld);
  p.B = input->DataPtr();
  p.ldb = static_cast<int>(*in_ld);
  p.C = output->DataPtr();
  p.ldc = static_cast<int>(out_features);
  p.alpha = 1.0f;
  p.beta = beta;
  p.batch_count = 1;
  p.input_dtype = dtype;
  p.output_dtype = dtype;
  DispatchGemm(dev, p);
  StrideFeedback::Instance().RecordZeroCopyHit("LinearForward");
  return output;
}

std::shared_ptr<Tensor> TryGenericStridedLinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  if (!weight || !grad_output) {
    return nullptr;
  }
  const Device dev = grad_output->GetDevice();
  const DataType compute_dtype = weight->Dtype();
  if (!IsEligibleExternalGemm(dev, compute_dtype) ||
      weight->Dims().size() != 2 || grad_output->Dims().size() < 2) {
    return nullptr;
  }

  const auto w_layout =
      InspectBlasMatrixLayout(weight->Dims()[0], weight->Dims()[1],
                              weight->Strides()[0], weight->Strides()[1]);
  if (!w_layout.supported || !FitsInt32(w_layout.ld) ||
      !FitsInt32(in_features) || !FitsInt32(out_features)) {
    return nullptr;
  }

  auto go_promoted = EnsureCastToComputeDtype(grad_output, compute_dtype);
  int64_t bs = 0;
  int64_t go_cols = 0;
  const auto go_ld = TryFlattenTo2DRowMajorLd(
      go_promoted->Dims(), go_promoted->Strides(), bs, go_cols);
  if (!go_ld.has_value() || go_cols != out_features || !FitsInt32(bs)) {
    return nullptr;
  }

  const DataType out_dtype = ExternalBackwardOutputDtype(compute_dtype);
  auto grad_input = std::make_shared<Tensor>(input_dims, out_dtype, dev);

  // transpose=true: weight is [out, in], grad_in = grad_out @ weight.
  // transpose=false: weight is [in, out], grad_in = grad_out @ weight^T.
  const bool need_trans_a =
      transpose ? !w_layout.is_row_major : w_layout.is_row_major;
  GemmParams p;
  p.trans_a =
      need_trans_a ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  p.trans_b = GemmTranspose::kNoTranspose;
  p.m = static_cast<int>(in_features);
  p.n = static_cast<int>(bs);
  p.k = static_cast<int>(out_features);
  p.A = weight->DataPtr();
  p.lda = static_cast<int>(w_layout.ld);
  p.B = go_promoted->DataPtr();
  p.ldb = static_cast<int>(*go_ld);
  p.C = grad_input->DataPtr();
  p.ldc = static_cast<int>(in_features);
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.batch_count = 1;
  p.input_dtype = compute_dtype;
  p.output_dtype = out_dtype;
  DispatchGemm(dev, p);
  StrideFeedback::Instance().RecordZeroCopyHit("LinearBackwardInput");
  return grad_input;
}

std::shared_ptr<Tensor> TryGenericStridedLinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  if (!input || !grad_output) {
    return nullptr;
  }
  const Device dev = grad_output->GetDevice();
  const DataType compute_dtype = input->Dtype();
  if (!IsEligibleExternalGemm(dev, compute_dtype) || input->Dims().size() < 2 ||
      grad_output->Dims().size() < 2) {
    return nullptr;
  }

  auto go_promoted = EnsureCastToComputeDtype(grad_output, compute_dtype);
  int64_t bs_in = 0;
  int64_t in_cols = 0;
  int64_t bs_go = 0;
  int64_t go_cols = 0;
  const auto in_ld =
      TryFlattenTo2DRowMajorLd(input->Dims(), input->Strides(), bs_in, in_cols);
  const auto go_ld = TryFlattenTo2DRowMajorLd(
      go_promoted->Dims(), go_promoted->Strides(), bs_go, go_cols);
  if (!in_ld.has_value() || !go_ld.has_value() || bs_in != bs_go ||
      in_cols != in_features || go_cols != out_features || !FitsInt32(bs_in) ||
      !FitsInt32(in_features) || !FitsInt32(out_features)) {
    return nullptr;
  }

  const DataType out_dtype = ExternalBackwardOutputDtype(compute_dtype);
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = std::make_shared<Tensor>(weight_dims, out_dtype, dev);

  const int m = static_cast<int>(transpose ? in_features : out_features);
  const int n = static_cast<int>(transpose ? out_features : in_features);
  const void *a = transpose ? input->DataPtr() : go_promoted->DataPtr();
  const void *b = transpose ? go_promoted->DataPtr() : input->DataPtr();
  const int lda = static_cast<int>(transpose ? *in_ld : *go_ld);
  const int ldb = static_cast<int>(transpose ? *go_ld : *in_ld);
  const int ldc = m;

  GemmParams p;
  p.trans_a = GemmTranspose::kNoTranspose;
  p.trans_b = GemmTranspose::kTranspose;
  p.m = m;
  p.n = n;
  p.k = static_cast<int>(bs_in);
  p.A = a;
  p.lda = lda;
  p.B = b;
  p.ldb = ldb;
  p.C = grad_weight->DataPtr();
  p.ldc = ldc;
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.batch_count = 1;
  p.input_dtype = compute_dtype;
  p.output_dtype = out_dtype;
  DispatchGemm(dev, p);
  StrideFeedback::Instance().RecordZeroCopyHit("LinearBackwardWeight");
  return grad_weight;
}

std::shared_ptr<Tensor> TryGenericStridedMatmulForward(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &input2) {
  if (!input1 || !input2) {
    return nullptr;
  }
  const Device dev = input1->GetDevice();
  const DataType dtype = input1->Dtype();
  if (!IsEligibleExternalGemm(dev, dtype) || input2->Dtype() != dtype) {
    return nullptr;
  }
  const auto &d1 = input1->Dims();
  const auto &d2 = input2->Dims();
  if (d1.size() < 2 || d2.size() != d1.size()) {
    return nullptr;
  }
  std::vector<int64_t> out_dims = d1;
  out_dims.back() = d2.back();
  auto output = std::make_shared<Tensor>(out_dims, dtype, dev);
  if (!LaunchGenericBatchedMatmul(dev, dtype, dtype, input1->DataPtr(), d1,
                                  input1->Strides(), input2->DataPtr(), d2,
                                  input2->Strides(), output->DataPtr(),
                                  output->Dims(), output->Strides())) {
    return nullptr;
  }
  StrideFeedback::Instance().RecordZeroCopyHit("MatmulForward");
  return output;
}

std::shared_ptr<Tensor> TryGenericStridedMatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  if (!other || !grad_output) {
    return nullptr;
  }
  const Device dev = grad_output->GetDevice();
  const DataType compute_dtype = other->Dtype();
  if (!IsEligibleExternalGemm(dev, compute_dtype)) {
    return nullptr;
  }
  const auto &od = other->Dims();
  const auto &os = other->Strides();
  const auto &gd = grad_output->Dims();
  if (od.size() < 2 || gd.size() != od.size()) {
    return nullptr;
  }

  auto go_promoted = EnsureCastToComputeDtype(grad_output, compute_dtype);
  const size_t ndim = od.size();
  // View other^T by swapping last two dims/strides (zero-copy).
  std::vector<int64_t> other_t_dims = od;
  std::vector<int64_t> other_t_strides = os;
  std::swap(other_t_dims[ndim - 2], other_t_dims[ndim - 1]);
  std::swap(other_t_strides[ndim - 2], other_t_strides[ndim - 1]);

  const DataType out_dtype = ExternalBackwardOutputDtype(compute_dtype);
  auto grad_input = std::make_shared<Tensor>(input_dims, out_dtype, dev);
  if (!LaunchGenericBatchedMatmul(
          dev, compute_dtype, out_dtype, go_promoted->DataPtr(),
          go_promoted->Dims(), go_promoted->Strides(), other->DataPtr(),
          other_t_dims, other_t_strides, grad_input->DataPtr(),
          grad_input->Dims(), grad_input->Strides())) {
    return nullptr;
  }
  StrideFeedback::Instance().RecordZeroCopyHit("MatmulBackwardInput");
  return grad_input;
}

std::shared_ptr<Tensor> TryGenericStridedMatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  if (!input || !grad_output) {
    return nullptr;
  }
  const Device dev = grad_output->GetDevice();
  const DataType compute_dtype = input->Dtype();
  if (!IsEligibleExternalGemm(dev, compute_dtype)) {
    return nullptr;
  }
  const auto &id = input->Dims();
  const auto &is = input->Strides();
  const auto &gd = grad_output->Dims();
  if (id.size() < 2 || gd.size() != id.size()) {
    return nullptr;
  }

  auto go_promoted = EnsureCastToComputeDtype(grad_output, compute_dtype);
  const size_t ndim = id.size();
  // View input^T by swapping last two dims/strides (zero-copy).
  std::vector<int64_t> in_t_dims = id;
  std::vector<int64_t> in_t_strides = is;
  std::swap(in_t_dims[ndim - 2], in_t_dims[ndim - 1]);
  std::swap(in_t_strides[ndim - 2], in_t_strides[ndim - 1]);

  const DataType out_dtype = ExternalBackwardOutputDtype(compute_dtype);
  auto grad_other = std::make_shared<Tensor>(other_dims, out_dtype, dev);
  if (!LaunchGenericBatchedMatmul(dev, compute_dtype, out_dtype,
                                  input->DataPtr(), in_t_dims, in_t_strides,
                                  go_promoted->DataPtr(), go_promoted->Dims(),
                                  go_promoted->Strides(), grad_other->DataPtr(),
                                  grad_other->Dims(), grad_other->Strides())) {
    return nullptr;
  }
  StrideFeedback::Instance().RecordZeroCopyHit("MatmulBackwardOther");
  return grad_other;
}

}  // namespace infini_train
