#include "infini_train/src/kernels/common/strided_blas.h"

#ifndef USE_CUDA

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/common/linear_validation.h"
#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::common {
namespace {

constexpr int64_t kMaxGroupedGemmHostLaunches = 256;

int CheckedInt32(int64_t value, const char *name) {
  if (value < 0 || value > std::numeric_limits<int>::max()) {
    throw std::overflow_error(std::string(name) + " exceeds int32 range");
  }
  return static_cast<int>(value);
}

int64_t CheckedMulInt64(int64_t a, int64_t b, const char *name) {
  if (a < 0 || b < 0 ||
      (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
    throw std::overflow_error(std::string(name) + " overflows int64");
  }
  return a * b;
}

int64_t CheckedProductInt64(const std::vector<int64_t> &dims, size_t begin,
                            size_t end, const char *name) {
  int64_t product = 1;
  for (size_t i = begin; i < end; ++i) {
    product = CheckedMulInt64(product, dims[i], name);
  }
  return product;
}

bool MatchesStride(int64_t outer_stride, int64_t extent, int64_t inner_stride) {
  int64_t expected = 0;
  return !__builtin_mul_overflow(extent, inner_stride, &expected) &&
         outer_stride == expected;
}

int64_t CheckedLinearOffset(int64_t index, int64_t stride, int64_t base = 0) {
  int64_t elements = 0;
  CHECK(!__builtin_mul_overflow(index, stride, &elements));
  CHECK(!__builtin_add_overflow(base, elements, &elements));
  return elements;
}

int64_t CheckedByteOffset(int64_t elements, size_t elem_bytes) {
  int64_t bytes = 0;
  CHECK(!__builtin_mul_overflow(elements, elem_bytes, &bytes));
  return bytes;
}

std::optional<int64_t> AffineStride(const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &strides,
                                    size_t begin, size_t end) {
  int64_t count = 1;
  std::optional<int64_t> base;
  for (size_t i = end; i-- > begin;) {
    const int64_t d = dims[i];
    if (d <= 0) return int64_t{0};
    if (d == 1) continue;
    const int64_t s = strides[i];
    if (s < 0) return std::nullopt;
    if (!base) {
      base = s;
    } else {
      int64_t expected = 0;
      if (__builtin_mul_overflow(*base, count, &expected) || s != expected) {
        return std::nullopt;
      }
    }
    if (__builtin_mul_overflow(count, d, &count)) return std::nullopt;
  }
  return base.value_or(0);
}

struct MatrixPlan {
  std::shared_ptr<Tensor> tensor;
  int leading = 1;
  int64_t batch_stride = 0;
  std::optional<int64_t> optional_batch_stride;
  bool transposed = false;
  bool needs_pack = false;
  unsigned arg_index = 0;

  GemmTranspose Operation(bool logical_transpose = false) const {
    return transposed != logical_transpose ? GemmTranspose::kTranspose
                                           : GemmTranspose::kNoTranspose;
  }
};

MatrixPlan PlanMatrix(const std::shared_ptr<Tensor> &tensor, bool flatten_rows,
                      const char *op, unsigned arg_index) {
  MatrixPlan plan;
  plan.tensor = tensor;
  plan.arg_index = arg_index;

  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t n = dims.size();
  const int64_t cols = dims.back();
  const int64_t rows = flatten_rows
                           ? CheckedProductInt64(dims, 0, n - 1, "matrix rows")
                           : dims[n - 2];
  std::optional<int64_t> row_stride = strides[n - 2];
  if (flatten_rows) row_stride = AffineStride(dims, strides, 0, n - 1);
  const int64_t col_stride = strides.back();

  bool matrix_ok = false;
  int leading = 1;
  bool transposed = false;
  if (row_stride) {
    if ((cols <= 1 || col_stride == 1) &&
        (rows <= 1 || *row_stride >= std::max<int64_t>(1, cols)) &&
        (rows <= 1 || *row_stride <= std::numeric_limits<int>::max())) {
      leading = rows <= 1 ? static_cast<int>(std::max<int64_t>(1, cols))
                          : static_cast<int>(*row_stride);
      transposed = false;
      matrix_ok = true;
    } else if ((rows <= 1 || *row_stride == 1) &&
               (cols <= 1 || col_stride >= rows) &&
               col_stride <= std::numeric_limits<int>::max()) {
      leading =
          cols <= 1 ? static_cast<int>(rows) : static_cast<int>(col_stride);
      transposed = true;
      matrix_ok = true;
    }
  }

  std::optional<int64_t> batch_stride = int64_t{0};
  if (!flatten_rows) {
    batch_stride = AffineStride(dims, strides, 0, n - 2);
  }

  if (!matrix_ok) {
    plan.needs_pack = true;
    if (StrideFeedback::Enabled()) [[unlikely]] {
      detail::RecordKernelStrideFallback(op, *tensor,
                                         StrideFallbackReason::kNonAffineMatrix,
                                         tensor->SizeInBytes(), arg_index);
    }
    return plan;
  }

  plan.leading = leading;
  plan.transposed = transposed;
  plan.optional_batch_stride = batch_stride;
  plan.batch_stride = batch_stride.value_or(0);
  return plan;
}

// PlanMatrix / PlanLinearRows already attributed these bytes to the
// operation. Copy directly to avoid a second requested_contiguous event.
std::shared_ptr<Tensor> PackOperand(const std::shared_ptr<Tensor> &src) {
  auto packed =
      std::make_shared<Tensor>(src->Dims(), src->Dtype(), src->GetDevice());
  packed->CopyFrom(*src);
  return packed;
}

void FinalizeMatrixPlan(MatrixPlan &plan, bool flatten_rows) {
  if (!plan.needs_pack) return;
  autograd::NoGradGuard guard;
  auto packed = PackOperand(plan.tensor);
  const auto &dims = packed->Dims();
  const size_t n = dims.size();
  const int64_t cols = dims.back();
  const int64_t rows = flatten_rows
                           ? CheckedProductInt64(dims, 0, n - 1, "matrix rows")
                           : dims[n - 2];
  plan.tensor = std::move(packed);
  plan.leading = CheckedInt32(std::max<int64_t>(1, cols), "matrix ld");
  plan.transposed = false;
  plan.batch_stride = flatten_rows ? 0 : CheckedMulInt64(rows, cols, "batch");
  plan.optional_batch_stride = plan.batch_stride;
  plan.needs_pack = false;
}

struct LinearRowsPlan {
  std::shared_ptr<Tensor> tensor;
  int rows = 0;
  int leading = 1;
  int batch = 1;
  int64_t batch_stride = 0;
  bool transposed = false;
  bool needs_pack = false;

  GemmTranspose Operation() const {
    return transposed ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  }
};

LinearRowsPlan PlanLinearRows(const std::shared_ptr<Tensor> &tensor,
                              const char *op, unsigned arg_index) {
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t row_rank = dims.size() - 1;
  const int64_t width = dims.back();
  const int64_t col_stride = strides.back();
  const int min_row_major_ld =
      CheckedInt32(std::max<int64_t>(1, width), "Linear row-major ld");

  const auto try_split = [&](size_t split) -> std::optional<LinearRowsPlan> {
    const auto batch_stride = AffineStride(dims, strides, 0, split);
    const auto row_stride = AffineStride(dims, strides, split, row_rank);
    if (!batch_stride || !row_stride) return std::nullopt;
    const int64_t batch = CheckedProductInt64(dims, 0, split, "Linear batch");
    const int64_t rows =
        CheckedProductInt64(dims, split, row_rank, "Linear rows");
    if (batch > std::numeric_limits<int>::max() ||
        rows > std::numeric_limits<int>::max()) {
      return std::nullopt;
    }
    if ((width <= 1 || col_stride == 1) &&
        (rows <= 1 || *row_stride >= min_row_major_ld) &&
        (rows <= 1 || *row_stride <= std::numeric_limits<int>::max())) {
      LinearRowsPlan res;
      res.tensor = tensor;
      res.rows = static_cast<int>(rows);
      res.leading =
          rows <= 1 ? min_row_major_ld : static_cast<int>(*row_stride);
      res.batch = static_cast<int>(batch);
      res.batch_stride = batch > 1 ? *batch_stride : 0;
      res.transposed = false;
      return res;
    }
    if ((rows <= 1 || *row_stride == 1) && (width <= 1 || col_stride >= rows) &&
        col_stride <= std::numeric_limits<int>::max()) {
      LinearRowsPlan res;
      res.tensor = tensor;
      res.rows = static_cast<int>(rows);
      res.leading =
          width <= 1 ? static_cast<int>(rows) : static_cast<int>(col_stride);
      res.batch = static_cast<int>(batch);
      res.batch_stride = batch > 1 ? *batch_stride : 0;
      res.transposed = true;
      return res;
    }
    return std::nullopt;
  };

  if (auto flat = try_split(0)) return *flat;
  for (size_t split = 1; split < row_rank; ++split) {
    if (auto batched = try_split(split)) return *batched;
  }

  LinearRowsPlan fallback;
  fallback.tensor = tensor;
  fallback.needs_pack = true;
  if (StrideFeedback::Enabled()) [[unlikely]] {
    detail::RecordKernelStrideFallback(
        op, *tensor, StrideFallbackReason::kNonAffineMatrixRows,
        tensor->SizeInBytes(), arg_index);
  }
  return fallback;
}

void FinalizeLinearRowsPlan(LinearRowsPlan &plan) {
  if (!plan.needs_pack) return;
  autograd::NoGradGuard guard;
  auto packed = PackOperand(plan.tensor);
  const auto &dims = packed->Dims();
  const int64_t total_rows =
      CheckedProductInt64(dims, 0, dims.size() - 1, "Linear total_rows");
  const int min_ld =
      CheckedInt32(std::max<int64_t>(1, dims.back()), "Linear packed ld");
  plan.tensor = std::move(packed);
  plan.rows = CheckedInt32(total_rows, "Linear packed rows");
  plan.leading = min_ld;
  plan.batch = 1;
  plan.batch_stride = 0;
  plan.transposed = false;
  plan.needs_pack = false;
}

void RunLinearGemm(const Device &device, const MatrixPlan &matrix,
                   bool transpose_matrix, const LinearRowsPlan &rows,
                   int out_cols, int in_cols, DataType compute_dtype,
                   DataType output_dtype, float beta, void *output) {
  const bool batched = rows.batch > 1;
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = matrix.Operation(transpose_matrix),
          .trans_b = rows.Operation(),
          .m = out_cols,
          .n = rows.rows,
          .k = in_cols,
          .A = matrix.tensor->DataPtr(),
          .lda = matrix.leading,
          .B = rows.tensor->DataPtr(),
          .ldb = rows.leading,
          .C = output,
          .ldc = out_cols,
          .alpha = 1.0f,
          .beta = beta,
          .batch_count = rows.batch,
          .stride_a = 0,
          .stride_b = batched ? rows.batch_stride : 0,
          .stride_c = batched ? static_cast<int64_t>(rows.rows) * out_cols : 0,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });
}

std::shared_ptr<Tensor> AllocateBiasInitializedOutput(
    const std::shared_ptr<Tensor> &bias, const std::vector<int64_t> &out_dims,
    int64_t bs, int64_t out_features, DataType dtype, Device device) {
  autograd::NoGradGuard no_grad;
  auto bias_dense = bias->IsContiguous() ? bias : bias->Contiguous();
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey repeat_key{device.type(),
                                         "RepeatInterleaveForward"};
  if (bs > 0 && out_features > 0 && dispatcher.HasKernel(repeat_key) &&
      dispatcher.GetKernel(repeat_key).Capabilities().SupportsDtype(dtype)) {
    auto bias_2d =
        TensorAccess::Alias(*bias_dense, {1, out_features}, {out_features, 1});
    auto repeated = dispatcher.Call<std::shared_ptr<Tensor>>(
        repeat_key, bias_2d, bs, int64_t{0});
    if (!repeated || repeated->GetDevice() != device ||
        repeated->Dtype() != dtype || !repeated->IsContiguous() ||
        repeated->Dims().size() != 2 || repeated->Dims()[0] != bs ||
        repeated->Dims()[1] != out_features) {
      throw std::runtime_error("Invalid RepeatInterleaveForward bias result");
    }
    return TensorAccess::Alias(*repeated, out_dims,
                               layout::ContiguousStrides(out_dims));
  }
  auto output = std::make_shared<Tensor>(out_dims, dtype, device);
  if (!output->NumElements()) return output;
  auto expanded = TensorAccess::Alias(*bias_dense, {1, out_features}, {0, 1})
                      ->Expand({bs, out_features});
  TensorAccess::Alias(*output, {bs, out_features}, {out_features, 1})
      ->CopyFrom(*expanded);
  return output;
}

std::shared_ptr<Tensor> LinearForwardImpl(std::shared_ptr<Tensor> input,
                                          std::shared_ptr<Tensor> weight,
                                          bool transpose,
                                          std::shared_ptr<Tensor> bias) {
  const auto out_dims =
      detail::LinearOutputDims(input, weight, transpose, bias);
  const auto &in_dims = input->Dims();
  const int64_t bs =
      CheckedProductInt64(in_dims, 0, in_dims.size() - 1, "LinearForward bs");
  (void)CheckedInt32(bs, "LinearForward bs");
  const int64_t in_features = in_dims.back();
  const int64_t out_features = out_dims.back();
  const int in_cols = CheckedInt32(in_features, "LinearForward in_features");
  const int out_cols = CheckedInt32(out_features, "LinearForward out_features");
  const auto dtype = input->Dtype();
  const auto device = input->GetDevice();

  if (weight->Dtype() != dtype) {
    throw std::invalid_argument("LinearForward: input/weight dtype mismatch");
  }
  if (bias && bias->Dtype() != dtype) {
    throw std::invalid_argument("LinearForward: input/bias dtype mismatch");
  }

  if (bs == 0 || out_features == 0) {
    return std::make_shared<Tensor>(out_dims, dtype, device);
  }
  if (in_features == 0) {
    if (bias) {
      return AllocateBiasInitializedOutput(bias, out_dims, bs, out_features,
                                           dtype, device);
    }
    auto output = std::make_shared<Tensor>(out_dims, dtype, device);
    output->Fill(0.0f);
    return output;
  }

  auto rows = PlanLinearRows(input, "LinearForward", 0);
  auto weights = PlanMatrix(weight, false, "LinearForward", 1);
  FinalizeLinearRowsPlan(rows);
  FinalizeMatrixPlan(weights, false);

  std::shared_ptr<Tensor> output;
  float beta = 0.0f;
  if (bias) {
    output = AllocateBiasInitializedOutput(bias, out_dims, bs, out_features,
                                           dtype, device);
    beta = 1.0f;
  } else {
    output = std::make_shared<Tensor>(out_dims, dtype, device);
  }

  RunLinearGemm(device, weights, transpose, rows, out_cols, in_cols, dtype,
                dtype, beta, output->DataPtr());
  return output;
}

std::shared_ptr<Tensor> LinearBackwardInputImpl(
    std::shared_ptr<Tensor> weight, std::shared_ptr<Tensor> grad_output,
    bool transpose, int64_t in_features, int64_t out_features,
    std::vector<int64_t> input_dims) {
  detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                  out_features, input_dims);
  const int64_t bs = CheckedProductInt64(input_dims, 0, input_dims.size() - 1,
                                         "LinearBackwardInput bs");
  (void)CheckedInt32(bs, "LinearBackwardInput bs");
  const int in_cols =
      CheckedInt32(in_features, "LinearBackwardInput in_features");
  const int out_cols =
      CheckedInt32(out_features, "LinearBackwardInput out_features");

  const auto compute_dtype = weight->Dtype();
  const auto output_dtype = detail::LinearInputGradDtype(weight);
  const auto device = grad_output->GetDevice();
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, device);
  if (!grad_input->NumElements()) return grad_input;
  if (out_features == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  auto weights = PlanMatrix(weight, false, "LinearBackwardInput", 0);
  std::shared_ptr<Tensor> grad_for_gemm = grad_output;
  std::optional<LinearRowsPlan> rows;
  if (grad_output->Dtype() == compute_dtype) {
    rows = PlanLinearRows(grad_output, "LinearBackwardInput", 1);
  }
  FinalizeMatrixPlan(weights, false);
  if (rows) {
    FinalizeLinearRowsPlan(*rows);
  } else {
    autograd::NoGradGuard guard;
    grad_for_gemm = std::make_shared<Tensor>(grad_output->To(compute_dtype));
    rows = PlanLinearRows(grad_for_gemm, "LinearBackwardInput", 1);
    FinalizeLinearRowsPlan(*rows);
  }

  RunLinearGemm(device, weights, !transpose, *rows, in_cols, out_cols,
                compute_dtype, output_dtype, 0.0f, grad_input->DataPtr());
  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeightImpl(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> grad_output,
    bool transpose, int64_t in_features, int64_t out_features) {
  CHECK(input && grad_output);
  const auto &in_dims = input->Dims();
  const auto &grad_dims = grad_output->Dims();
  CHECK_GE(in_dims.size(), 2);
  CHECK_EQ(in_dims.size(), grad_dims.size());
  for (size_t i = 0; i + 1 < in_dims.size(); ++i) {
    CHECK_EQ(in_dims[i], grad_dims[i]);
  }
  CHECK_EQ(in_dims.back(), in_features);
  CHECK_EQ(grad_dims.back(), out_features);

  const int64_t bs = CheckedProductInt64(in_dims, 0, in_dims.size() - 1,
                                         "LinearBackwardWeight bs");
  const int bs_i32 = CheckedInt32(bs, "LinearBackwardWeight bs");
  const int in_cols =
      CheckedInt32(in_features, "LinearBackwardWeight in_features");
  const int out_cols =
      CheckedInt32(out_features, "LinearBackwardWeight out_features");

  const auto compute_dtype = input->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  const auto device = grad_output->GetDevice();
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);
  if (!grad_weight->NumElements()) return grad_weight;
  if (bs == 0) {
    grad_weight->Fill(0.0f);
    return grad_weight;
  }

  auto input_matrix = PlanMatrix(input, true, "LinearBackwardWeight", 0);
  std::optional<MatrixPlan> grad_matrix;
  if (grad_output->Dtype() == compute_dtype) {
    grad_matrix = PlanMatrix(grad_output, true, "LinearBackwardWeight", 1);
  }
  FinalizeMatrixPlan(input_matrix, true);
  if (grad_matrix) {
    FinalizeMatrixPlan(*grad_matrix, true);
  } else {
    autograd::NoGradGuard guard;
    auto promoted = std::make_shared<Tensor>(grad_output->To(compute_dtype));
    grad_matrix = PlanMatrix(promoted, true, "LinearBackwardWeight", 1);
    FinalizeMatrixPlan(*grad_matrix, true);
  }

  const auto &left = transpose ? input_matrix : *grad_matrix;
  const auto &right = transpose ? *grad_matrix : input_matrix;
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = left.Operation(),
                                        .trans_b = right.Operation(true),
                                        .m = transpose ? in_cols : out_cols,
                                        .n = transpose ? out_cols : in_cols,
                                        .k = bs_i32,
                                        .A = left.tensor->DataPtr(),
                                        .lda = left.leading,
                                        .B = right.tensor->DataPtr(),
                                        .ldb = right.leading,
                                        .C = grad_weight->DataPtr(),
                                        .ldc = transpose ? in_cols : out_cols,
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = 1,
                                        .stride_a = 0,
                                        .stride_b = 0,
                                        .stride_c = 0,
                                        .input_dtype = compute_dtype,
                                        .output_dtype = output_dtype,
                                    });
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBiasImpl(
    std::shared_ptr<Tensor> grad_output, int64_t out_features) {
  CHECK(grad_output);
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs =
      CheckedProductInt64(dims, 0, dims.size() - 1, "LinearBackwardBias bs");
  (void)CheckedInt32(out_features, "LinearBackwardBias out_features");

  const auto compute_dtype = grad_output->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  const auto device = grad_output->GetDevice();
  if (out_features == 0) {
    return std::make_shared<Tensor>(std::vector<int64_t>{0}, output_dtype,
                                    device);
  }
  if (bs == 0) {
    auto zero = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                         output_dtype, device);
    zero->Fill(0.0f);
    return zero;
  }

  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey native_key{device.type(), "LinearBackwardBias"};
  if (grad_output->IsContiguous() && dispatcher.HasKernel(native_key)) {
    return dispatcher.Call<std::shared_ptr<Tensor>>(native_key, grad_output,
                                                    out_features);
  }

  autograd::NoGradGuard no_grad;
  auto packed =
      grad_output->IsContiguous() ? grad_output : grad_output->Contiguous();
  if (packed->Dtype() != output_dtype) {
    packed = std::make_shared<Tensor>(packed->To(output_dtype));
  }
  auto rows_2d =
      TensorAccess::Alias(*packed, {bs, out_features}, {out_features, 1});
  return dispatcher.Call<std::shared_ptr<Tensor>>({device.type(), "SumForward"},
                                                  rows_2d, int64_t{0}, false);
}

struct GroupedBatchPlan {
  int64_t outer = 1;
  int64_t middle = 1;
  int64_t inner = 1;
  int64_t a_outer = 0;
  int64_t b_outer = 0;
  int64_t a_middle = 0;
  int64_t b_middle = 0;
  int64_t a_inner = 0;
  int64_t b_inner = 0;
};

int64_t EstimateGroupedLaunches(const GroupedBatchPlan &batch,
                                bool &merge_outer, bool &merge_inner) {
  merge_outer = batch.middle == 1 || batch.outer <= 1 ||
                (MatchesStride(batch.a_outer, batch.middle, batch.a_middle) &&
                 MatchesStride(batch.b_outer, batch.middle, batch.b_middle));
  merge_inner = batch.inner == 1 ||
                (MatchesStride(batch.a_middle, batch.inner, batch.a_inner) &&
                 MatchesStride(batch.b_middle, batch.inner, batch.b_inner));
  if (merge_outer || merge_inner) {
    int64_t groups = merge_outer ? batch.outer * batch.middle : batch.outer;
    const int64_t group_size =
        merge_outer ? batch.inner : batch.middle * batch.inner;
    const bool group_by_middle = merge_outer && batch.middle > 1;
    const int64_t group_stride_a =
        group_by_middle ? batch.a_middle : batch.a_outer;
    const int64_t group_stride_b =
        group_by_middle ? batch.b_middle : batch.b_outer;
    const bool step_by_head = merge_outer || batch.inner > 1;
    const int64_t inner_stride_a =
        step_by_head ? batch.a_inner : batch.a_middle;
    const int64_t inner_stride_b =
        step_by_head ? batch.b_inner : batch.b_middle;
    if (groups <= 1 ||
        (MatchesStride(group_stride_a, group_size, inner_stride_a) &&
         MatchesStride(group_stride_b, group_size, inner_stride_b))) {
      groups = 1;
    }
    return groups;
  }
  return batch.outer * batch.middle;
}

void RunGroupedGemmHostLoop(Device device, GemmParams p,
                            const GroupedBatchPlan &batch) {
  if (!p.batch_count || !p.m || !p.n) return;
  const int64_t middle_heads =
      CheckedMulInt64(batch.middle, batch.inner, "GroupedGemm middle * inner");
  CHECK_EQ(p.batch_count % middle_heads, 0);
  const size_t in_bytes = kDataTypeToSize.at(p.input_dtype);
  const size_t out_bytes = kDataTypeToSize.at(p.output_dtype);
  const auto *a = static_cast<const char *>(p.A);
  const auto *b = static_cast<const char *>(p.B);
  auto *c = static_cast<char *>(p.C);

  const auto check_input_span = [&](int64_t outer_s, int64_t middle_s,
                                    int64_t inner_s) {
    int64_t low = 0;
    int64_t high = 0;
    const auto add_axis = [&](int64_t count, int64_t stride) {
      if (count <= 1) return;
      auto &bound = stride < 0 ? low : high;
      bound = CheckedLinearOffset(count - 1, stride, bound);
    };
    add_axis(batch.outer, outer_s);
    add_axis(batch.middle, middle_s);
    add_axis(batch.inner, inner_s);
    CheckedByteOffset(low, in_bytes);
    CheckedByteOffset(high, in_bytes);
  };
  check_input_span(batch.a_outer, batch.a_middle, batch.a_inner);
  check_input_span(batch.b_outer, batch.b_middle, batch.b_inner);
  const int64_t c_batch_stride =
      static_cast<int64_t>(p.ldc) * static_cast<int64_t>(p.n);
  const auto output_offset = [&](int64_t index) {
    return CheckedByteOffset(CheckedLinearOffset(index, c_batch_stride),
                             out_bytes);
  };
  output_offset(p.batch_count - 1);

  bool merge_outer = false;
  bool merge_inner = false;
  (void)EstimateGroupedLaunches(batch, merge_outer, merge_inner);

  const auto call_gemm = [&](GemmParams group) {
    if (group.batch_count == 1) {
      group.stride_a = 0;
      group.stride_b = 0;
      group.stride_c = 0;
    }
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, group);
  };

  if (merge_outer || merge_inner) {
    int64_t groups = merge_outer ? batch.outer * batch.middle : batch.outer;
    int64_t group_size = merge_outer ? batch.inner : batch.middle * batch.inner;
    const bool group_by_middle = merge_outer && batch.middle > 1;
    int64_t group_stride_a = group_by_middle ? batch.a_middle : batch.a_outer;
    int64_t group_stride_b = group_by_middle ? batch.b_middle : batch.b_outer;
    const bool step_by_head = merge_outer || batch.inner > 1;
    const int64_t inner_stride_a =
        step_by_head ? batch.a_inner : batch.a_middle;
    const int64_t inner_stride_b =
        step_by_head ? batch.b_inner : batch.b_middle;

    if (groups <= 1 ||
        (MatchesStride(group_stride_a, group_size, inner_stride_a) &&
         MatchesStride(group_stride_b, group_size, inner_stride_b))) {
      groups = 1;
      group_size = p.batch_count;
      group_stride_a = 0;
      group_stride_b = 0;
    }
    auto group = p;
    group.batch_count = CheckedInt32(group_size, "GroupedGemm group_size");
    group.stride_a = group_size > 1 ? inner_stride_a : 0;
    group.stride_b = group_size > 1 ? inner_stride_b : 0;
    group.stride_c = group_size > 1 ? c_batch_stride : 0;
    for (int64_t g = 0; g < groups; ++g) {
      group.A = a + CheckedByteOffset(CheckedLinearOffset(g, group_stride_a),
                                      in_bytes);
      group.B = b + CheckedByteOffset(CheckedLinearOffset(g, group_stride_b),
                                      in_bytes);
      group.C = c + output_offset(CheckedLinearOffset(g, group_size));
      call_gemm(group);
    }
    return;
  }

  auto group = p;
  group.batch_count = CheckedInt32(batch.inner, "GroupedGemm inner");
  group.stride_a = batch.inner > 1 ? batch.a_inner : 0;
  group.stride_b = batch.inner > 1 ? batch.b_inner : 0;
  group.stride_c = batch.inner > 1 ? c_batch_stride : 0;
  for (int64_t i = 0; i < batch.outer; ++i) {
    const auto a_base = CheckedLinearOffset(i, batch.a_outer);
    const auto b_base = CheckedLinearOffset(i, batch.b_outer);
    const auto c_base = CheckedLinearOffset(i, middle_heads);
    for (int64_t j = 0; j < batch.middle; ++j) {
      group.A =
          a + CheckedByteOffset(CheckedLinearOffset(j, batch.a_middle, a_base),
                                in_bytes);
      group.B =
          b + CheckedByteOffset(CheckedLinearOffset(j, batch.b_middle, b_base),
                                in_bytes);
      group.C = c + output_offset(CheckedLinearOffset(j, batch.inner, c_base));
      call_gemm(group);
    }
  }
}

void ExecutePlannedMatmul(Device device, MatrixPlan &left, bool transpose_left,
                          MatrixPlan &right, bool transpose_right, int rows,
                          int cols, int k_dim, int batch_count,
                          DataType compute_dtype, DataType output_dtype,
                          void *out_ptr, const char *op_name) {
  const size_t rank = left.tensor->Dims().size();
  const bool can_group = (rank == 4 || rank == 5) && batch_count > 1;
  bool use_grouped = false;
  GroupedBatchPlan grouped_plan;

  // A matrix that needs packing will have dense batch strides. The other
  // operand may still require grouping, even if only one matrix is packed.
  const auto non_affine = [](const MatrixPlan &plan) {
    return !plan.needs_pack && !plan.optional_batch_stride;
  };
  if (batch_count > 1 && (non_affine(left) || non_affine(right))) {
    if (can_group) {
      const auto &dims = left.tensor->Dims();
      // Only the batch extents match. The packed matrix can be rectangular
      // and its stride must use its own row and column counts.
      const auto &packed = left.needs_pack ? left : right;
      const auto dense = packed.needs_pack
                             ? layout::ContiguousStrides(packed.tensor->Dims())
                             : std::vector<int64_t>{};
      const auto &ls = left.needs_pack ? dense : left.tensor->Strides();
      const auto &rs = right.needs_pack ? dense : right.tensor->Strides();
      const bool five = (rank == 5);
      grouped_plan.outer = five ? dims[0] : 1;
      grouped_plan.middle = dims[five ? 1 : 0];
      grouped_plan.inner = dims[five ? 2 : 1];
      grouped_plan.a_outer = five && dims[0] > 1 ? ls[0] : 0;
      grouped_plan.b_outer = five && dims[0] > 1 ? rs[0] : 0;
      grouped_plan.a_middle = grouped_plan.middle > 1 ? ls[five ? 1 : 0] : 0;
      grouped_plan.b_middle = grouped_plan.middle > 1 ? rs[five ? 1 : 0] : 0;
      grouped_plan.a_inner = grouped_plan.inner > 1 ? ls[five ? 2 : 1] : 0;
      grouped_plan.b_inner = grouped_plan.inner > 1 ? rs[five ? 2 : 1] : 0;
      bool merge_outer = false;
      bool merge_inner = false;
      const int64_t launches =
          EstimateGroupedLaunches(grouped_plan, merge_outer, merge_inner);
      if (launches <= kMaxGroupedGemmHostLaunches) {
        use_grouped = true;
      }
    }
    if (!use_grouped) {
      if (non_affine(left)) {
        left.needs_pack = true;
        if (StrideFeedback::Enabled()) [[unlikely]] {
          detail::RecordKernelStrideFallback(
              op_name, *left.tensor, StrideFallbackReason::kNonAffineMatrix,
              left.tensor->SizeInBytes(), left.arg_index);
        }
      }
      if (non_affine(right)) {
        right.needs_pack = true;
        if (StrideFeedback::Enabled()) [[unlikely]] {
          detail::RecordKernelStrideFallback(
              op_name, *right.tensor, StrideFallbackReason::kNonAffineMatrix,
              right.tensor->SizeInBytes(), right.arg_index);
        }
      }
    }
  }

  FinalizeMatrixPlan(left, false);
  FinalizeMatrixPlan(right, false);

  const int64_t stride_c =
      batch_count > 1 ? CheckedMulInt64(rows, cols, "Matmul stride_c") : 0;
  GemmParams params{
      .trans_a = left.Operation(transpose_left),
      .trans_b = right.Operation(transpose_right),
      .m = rows,
      .n = cols,
      .k = k_dim,
      .A = left.tensor->DataPtr(),
      .lda = left.leading,
      .B = right.tensor->DataPtr(),
      .ldb = right.leading,
      .C = out_ptr,
      .ldc = rows,
      .alpha = 1.0f,
      .beta = 0.0f,
      .batch_count = batch_count,
      .stride_a = batch_count > 1 ? left.batch_stride : 0,
      .stride_b = batch_count > 1 ? right.batch_stride : 0,
      .stride_c = stride_c,
      .input_dtype = compute_dtype,
      .output_dtype = output_dtype,
  };

  if (use_grouped) {
    RunGroupedGemmHostLoop(device, params, grouped_plan);
  } else {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
  }
}

std::shared_ptr<Tensor> MatmulForwardImpl(std::shared_ptr<Tensor> input,
                                          std::shared_ptr<Tensor> other) {
  CHECK(input && other);
  const auto &in_dims = input->Dims();
  const auto &other_dims = other->Dims();
  CHECK_GE(in_dims.size(), 2);
  CHECK_EQ(in_dims.size(), other_dims.size());
  if (input->Dtype() != other->Dtype()) {
    throw std::invalid_argument("MatmulForward: operand dtype mismatch");
  }

  const size_t rank = in_dims.size();
  for (size_t i = 0; i + 2 < rank; ++i) {
    CHECK_EQ(in_dims[i], other_dims[i]) << "Batch dims must match";
  }
  const int64_t m = in_dims[rank - 2];
  const int64_t k = in_dims[rank - 1];
  CHECK_EQ(k, other_dims[rank - 2]);
  const int64_t n = other_dims[rank - 1];

  const int64_t bs = CheckedProductInt64(in_dims, 0, rank - 2, "Matmul bs");
  const int m_i32 = CheckedInt32(m, "Matmul m");
  const int n_i32 = CheckedInt32(n, "Matmul n");
  const int k_i32 = CheckedInt32(k, "Matmul k");
  const int bs_i32 = CheckedInt32(bs, "Matmul batch_count");

  auto out_dims = in_dims;
  out_dims[rank - 1] = n;
  const auto dtype = input->Dtype();
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(out_dims, dtype, device);
  if (!output->NumElements()) return output;
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }

  // Arg 0 is `input` (right matrix B), Arg 1 is `other` (left matrix A).
  auto in_plan = PlanMatrix(input, false, "MatmulForward", 0);
  auto other_plan = PlanMatrix(other, false, "MatmulForward", 1);
  ExecutePlannedMatmul(device, other_plan, false, in_plan, false, n_i32, m_i32,
                       k_i32, bs_i32, dtype, dtype, output->DataPtr(),
                       "MatmulForward");
  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInputImpl(
    std::shared_ptr<Tensor> other, std::shared_ptr<Tensor> grad_output,
    std::vector<int64_t> input_dims) {
  CHECK(other && grad_output);
  const auto &other_dims = other->Dims();
  const auto &grad_dims = grad_output->Dims();
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_dims.size());
  CHECK_EQ(input_dims.size(), grad_dims.size());

  const size_t rank = grad_dims.size();
  for (size_t i = 0; i + 2 < rank; ++i) {
    CHECK_EQ(grad_dims[i], other_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], grad_dims[i]) << "Input batch dims must match";
  }
  const int64_t m = grad_dims[rank - 2];
  const int64_t k = other_dims[rank - 2];
  const int64_t n = other_dims[rank - 1];
  CHECK_EQ(n, grad_dims[rank - 1]);
  CHECK_EQ(input_dims[rank - 2], m);
  CHECK_EQ(input_dims[rank - 1], k);

  const int64_t bs =
      CheckedProductInt64(grad_dims, 0, rank - 2, "MatmulBackwardInput bs");
  const int m_i32 = CheckedInt32(m, "MatmulBackwardInput m");
  const int n_i32 = CheckedInt32(n, "MatmulBackwardInput n");
  const int k_i32 = CheckedInt32(k, "MatmulBackwardInput k");
  const int bs_i32 = CheckedInt32(bs, "MatmulBackwardInput batch_count");

  const auto compute_dtype = other->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  const auto device = grad_output->GetDevice();
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, device);
  if (!grad_input->NumElements()) return grad_input;
  if (n == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  auto other_plan = PlanMatrix(other, false, "MatmulBackwardInput", 0);
  std::optional<MatrixPlan> grad_plan;
  if (grad_output->Dtype() == compute_dtype) {
    grad_plan = PlanMatrix(grad_output, false, "MatmulBackwardInput", 1);
  } else {
    autograd::NoGradGuard guard;
    auto promoted = std::make_shared<Tensor>(grad_output->To(compute_dtype));
    grad_plan = PlanMatrix(promoted, false, "MatmulBackwardInput", 1);
  }
  ExecutePlannedMatmul(device, other_plan, true, *grad_plan, false, k_i32,
                       m_i32, n_i32, bs_i32, compute_dtype, output_dtype,
                       grad_input->DataPtr(), "MatmulBackwardInput");
  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOtherImpl(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> grad_output,
    std::vector<int64_t> other_dims) {
  CHECK(input && grad_output);
  const auto &in_dims = input->Dims();
  const auto &grad_dims = grad_output->Dims();
  CHECK_GE(in_dims.size(), 2);
  CHECK_EQ(in_dims.size(), grad_dims.size());
  CHECK_EQ(other_dims.size(), grad_dims.size());

  const size_t rank = in_dims.size();
  for (size_t i = 0; i + 2 < rank; ++i) {
    CHECK_EQ(in_dims[i], grad_dims[i]) << "Batch dims must match";
    CHECK_EQ(other_dims[i], in_dims[i]) << "Other batch dims must match";
  }
  const int64_t m = in_dims[rank - 2];
  const int64_t k = in_dims[rank - 1];
  const int64_t n = grad_dims[rank - 1];
  CHECK_EQ(m, grad_dims[rank - 2]);
  CHECK_EQ(other_dims[rank - 2], k);
  CHECK_EQ(other_dims[rank - 1], n);

  const int64_t bs =
      CheckedProductInt64(in_dims, 0, rank - 2, "MatmulBackwardOther bs");
  const int m_i32 = CheckedInt32(m, "MatmulBackwardOther m");
  const int n_i32 = CheckedInt32(n, "MatmulBackwardOther n");
  const int k_i32 = CheckedInt32(k, "MatmulBackwardOther k");
  const int bs_i32 = CheckedInt32(bs, "MatmulBackwardOther batch_count");

  const auto compute_dtype = input->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  const auto device = grad_output->GetDevice();
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype, device);
  if (!grad_other->NumElements()) return grad_other;
  if (m == 0) {
    grad_other->Fill(0.0f);
    return grad_other;
  }

  auto in_plan = PlanMatrix(input, false, "MatmulBackwardOther", 0);
  std::optional<MatrixPlan> grad_plan;
  if (grad_output->Dtype() == compute_dtype) {
    grad_plan = PlanMatrix(grad_output, false, "MatmulBackwardOther", 1);
  } else {
    autograd::NoGradGuard guard;
    auto promoted = std::make_shared<Tensor>(grad_output->To(compute_dtype));
    grad_plan = PlanMatrix(promoted, false, "MatmulBackwardOther", 1);
  }
  ExecutePlannedMatmul(device, *grad_plan, false, in_plan, true, n_i32, k_i32,
                       m_i32, bs_i32, compute_dtype, output_dtype,
                       grad_other->DataPtr(), "MatmulBackwardOther");
  return grad_other;
}

constexpr auto kPrivateUse1GemmDtypes =
    AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16>();
constexpr auto kPrivateUse1GemmCaps =
    DtypeCapabilities(true, kPrivateUse1GemmDtypes);
// Only the upstream gradient may be FP16. Routing validates the saved
// operand's GEMM dtype and the backward implementation casts before GEMM.
constexpr auto kPrivateUse1GradCaps = DtypeCapabilities(
    true, AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16,
                        DataType::kFLOAT16>());

}  // namespace

bool CanUsePrivateUse1StridedGemm(Device device, DataType dtype) {
  if (!device.IsPrivateUse1()) return false;
  if (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16) {
    return false;
  }
  if (LayoutConfig::Forced() || LayoutConfig::LegacyViews()) {
    return false;
  }
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey gemm_key{device.type(), "Gemm"};
  return dispatcher.HasKernel(gemm_key) &&
         dispatcher.GetKernel(gemm_key).Capabilities().SupportsDtype(dtype);
}

bool ShouldUsePrivateUse1LinearGemm(Device device, DataType dtype,
                                    const char *kernel_name,
                                    unsigned check_arg) {
  if (!CanUsePrivateUse1StridedGemm(device, dtype)) return false;
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey key{device.type(), kernel_name};
  if (!dispatcher.HasKernel(key)) return true;
  return !dispatcher.GetKernel(key).Capabilities().SupportsStridedArgument(
      check_arg);
}

bool ShouldUsePrivateUse1MatmulGemm(Device device, DataType dtype,
                                    const char *kernel_name) {
  if (!CanUsePrivateUse1StridedGemm(device, dtype)) return false;
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey key{device.type(), kernel_name};
  if (!dispatcher.HasKernel(key)) return true;
  return !dispatcher.GetKernel(key).Capabilities().SupportsStridedArgument(0) ||
         !dispatcher.GetKernel(key).Capabilities().SupportsStridedArgument(1);
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  static const KernelFunction kernel(&LinearForwardImpl, "LinearForward",
                                     Device::DeviceType::kPrivateUse1,
                                     kPrivateUse1GemmCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(input, weight, transpose, bias);
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  static const KernelFunction kernel(
      &LinearBackwardInputImpl, "LinearBackwardInput",
      Device::DeviceType::kPrivateUse1, kPrivateUse1GradCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(
      weight, grad_output, transpose, in_features, out_features, input_dims);
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  static const KernelFunction kernel(
      &LinearBackwardWeightImpl, "LinearBackwardWeight",
      Device::DeviceType::kPrivateUse1, kPrivateUse1GradCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(input, grad_output, transpose,
                                              in_features, out_features);
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  static const KernelFunction kernel(
      &LinearBackwardBiasImpl, "LinearBackwardBias",
      Device::DeviceType::kPrivateUse1, kPrivateUse1GemmCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(grad_output, out_features);
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  static const KernelFunction kernel(&MatmulForwardImpl, "MatmulForward",
                                     Device::DeviceType::kPrivateUse1,
                                     kPrivateUse1GemmCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(input, other);
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  static const KernelFunction kernel(
      &MatmulBackwardInputImpl, "MatmulBackwardInput",
      Device::DeviceType::kPrivateUse1, kPrivateUse1GradCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(other, grad_output, input_dims);
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  static const KernelFunction kernel(
      &MatmulBackwardOtherImpl, "MatmulBackwardOther",
      Device::DeviceType::kPrivateUse1, kPrivateUse1GradCaps);
  return kernel.Call<std::shared_ptr<Tensor>>(input, grad_output, other_dims);
}

std::shared_ptr<Tensor> ReduceExpandedGradient(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK(grad_output);
  const auto device = grad_output->GetDevice();
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey expand_key{device.type(), "ExpandBackward"};
  if (dispatcher.HasKernel(expand_key)) {
    return dispatcher.Call<std::shared_ptr<Tensor>>(expand_key, grad_output,
                                                    input_dims);
  }
  const auto dtype = grad_output->Dtype();
  if (!IsFloatingPointDType(dtype)) {
    throw std::runtime_error(
        "ExpandBackward fallback requires floating-point gradient dtype");
  }
  const auto &g_dims = grad_output->Dims();
  CHECK_GE(g_dims.size(), input_dims.size());
  const size_t pad = g_dims.size() - input_dims.size();
  for (size_t i = 0; i < input_dims.size(); ++i) {
    CHECK(input_dims[i] == 1 || input_dims[i] == g_dims[pad + i])
        << "ReduceExpandedGradient shape mismatch";
  }

  const size_t target_numel = layout::Numel(input_dims);
  if (target_numel == 0) {
    return std::make_shared<Tensor>(input_dims, dtype, device);
  }
  if (grad_output->NumElements() == 0) {
    auto zero = std::make_shared<Tensor>(input_dims, dtype, device);
    zero->Fill(0.0f);
    return zero;
  }

  autograd::NoGradGuard no_grad;
  auto current =
      grad_output->IsContiguous() ? grad_output : grad_output->Contiguous();
  const DataType acc_dtype =
      (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16)
          ? DataType::kFLOAT32
          : dtype;
  if (current->Dtype() != acc_dtype) {
    current = std::make_shared<Tensor>(current->To(acc_dtype));
  }
  for (int64_t axis = static_cast<int64_t>(g_dims.size()) - 1; axis >= 0;
       --axis) {
    const int64_t orig_extent =
        static_cast<size_t>(axis) < pad
            ? int64_t{1}
            : input_dims[static_cast<size_t>(axis) - pad];
    if (orig_extent == 1 && g_dims[static_cast<size_t>(axis)] > 1) {
      current = dispatcher.Call<std::shared_ptr<Tensor>>(
          {device.type(), "SumForward"}, current, axis, true);
    }
  }
  if (!current->IsContiguous()) {
    current = current->Contiguous();
  }
  auto reshaped = TensorAccess::Alias(*current, input_dims,
                                      layout::ContiguousStrides(input_dims));
  if (reshaped->Dtype() != dtype) {
    return std::make_shared<Tensor>(reshaped->To(dtype));
  }
  return reshaped;
}

}  // namespace infini_train::kernels::common

#endif  // !USE_CUDA
