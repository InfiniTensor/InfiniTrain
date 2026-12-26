#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/stride_feedback_internal.h"

namespace infini_train::kernels::cuda {

struct MatrixOperand {
  std::shared_ptr<Tensor> tensor;
  int leading;
  bool transposed;
  int64_t batch_stride;
  bool grouped_batch = false;

  constexpr GemmTranspose Operation(bool transpose = false) const {
    return transposed != transpose ? GemmTranspose::kTranspose
                                   : GemmTranspose::kNoTranspose;
  }
};

// Return the element distance between successive flattened coordinates, or -1
// when these axes cannot be represented by a constant stride.
inline int64_t AffineStride(const Tensor &t, size_t begin, size_t end,
                            int64_t singleton_stride) {
  int64_t stride = -1, count = 1;
  for (size_t axis = end; axis-- > begin;) {
    if (t.Dims()[axis] <= 1) continue;
    if (stride < 0) stride = t.Strides()[axis];
    int64_t expected;
    if (__builtin_mul_overflow(stride, count, &expected) ||
        t.Strides()[axis] != expected)
      return -1;
    count = CheckedMulInt64(count, t.Dims()[axis], "AffineStride count");
  }
  return stride < 0 ? singleton_stride : stride;
}

inline MatrixOperand PrepareMatrix(const std::shared_ptr<Tensor> &tensor,
                                   bool flatten_rows, const char *op,
                                   unsigned arg_index,
                                   bool allow_grouped = false) {
  const auto &dims = tensor->Dims();
  const size_t rank = dims.size();
  const int64_t cols = dims.back();
  const int64_t rows =
      flatten_rows && cols ? tensor->NumElements() / cols : dims[rank - 2];
  constexpr auto kMaxLeading = std::numeric_limits<int>::max();
  (void)CheckedInt32(rows, "PrepareMatrix rows");
  (void)CheckedInt32(cols, "PrepareMatrix cols");
  if (tensor->IsContiguous())
    return {tensor, static_cast<int>(std::max<int64_t>(1, cols)), false,
            CheckedMulInt64(rows, cols, "PrepareMatrix batch_stride")};
  const auto &strides = tensor->Strides();
  const int64_t rs = flatten_rows ? AffineStride(*tensor, 0, rank - 1, cols)
                                  : strides[rank - 2];
  const int64_t cs = strides.back();
  auto bs = flatten_rows ? int64_t{0} : AffineStride(*tensor, 0, rank - 2, 0);
  const bool grouped = bs < 0 && allow_grouped && (rank == 4 || rank == 5) &&
                       Dispatcher::Instance().HasKernel(
                           {tensor->GetDevice().type(), "GroupedGemm"});
  if (grouped) bs = strides[rank - 3];
  // A singleton axis never advances its pointer. Use the minimum legal
  // leading dimension there, even if the tensor stores a much larger stride.
  const int64_t row_ld = rows <= 1 ? std::max<int64_t>(1, cols) : rs;
  if (bs >= 0 && (cols <= 1 || cs == 1) &&
      row_ld >= std::max<int64_t>(1, cols) && row_ld <= kMaxLeading)
    return {tensor, static_cast<int>(row_ld), false, bs, grouped};
  const int64_t col_ld = cols <= 1 ? std::max<int64_t>(1, rows) : cs;
  if (bs >= 0 && (rows <= 1 || rs == 1) &&
      col_ld >= std::max<int64_t>(1, rows) && col_ld <= kMaxLeading)
    return {tensor, static_cast<int>(col_ld), true, bs, grouped};
  auto packed =
      std::make_shared<Tensor>(dims, tensor->Dtype(), tensor->GetDevice());
  detail::RecordKernelStrideFallback(op, *tensor,
                                     StrideFallbackReason::kNonAffineMatrix,
                                     tensor->SizeInBytes(), arg_index);
  packed->CopyFrom(*tensor);
  return {packed, static_cast<int>(std::max<int64_t>(1, cols)), false,
          CheckedMulInt64(rows, cols, "PrepareMatrix batch_stride")};
}
}  // namespace infini_train::kernels::cuda
