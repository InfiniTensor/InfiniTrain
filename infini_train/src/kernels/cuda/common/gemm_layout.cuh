#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

struct GemmOperand {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose transpose;
  int leading_dimension;
  int64_t batch_stride;
};

inline GemmTranspose OppositeTranspose(GemmTranspose transpose) {
  return transpose == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                                : GemmTranspose::kTranspose;
}

inline int GemmDimension(int64_t dimension) {
  CHECK_GE(dimension, 0);
  CHECK_LE(dimension, std::numeric_limits<int>::max());
  return static_cast<int>(dimension);
}

// The increment of a row-major traversal through the prefix dimensions.
inline std::optional<int64_t> FlattenedStride(const Tensor &tensor,
                                              size_t prefix) {
  std::optional<int64_t> step;
  int64_t count = 1;
  for (size_t axis = prefix; axis-- > 0;) {
    const auto size = tensor.Dims()[axis];
    if (size <= 1) {
      continue;
    }
    const auto stride = tensor.Strides()[axis];
    if (!step) {
      step = stride;
    }
    if (*step > std::numeric_limits<int64_t>::max() / count ||
        stride != *step * count) {
      return std::nullopt;
    }
    count *= size;
  }
  return step.value_or(1);
}

inline GemmOperand PrepareGemmOperand(const std::shared_ptr<Tensor> &value,
                                      int64_t rows, int64_t columns,
                                      int64_t batch_count, bool flatten_rows,
                                      const std::string &kernel, size_t index) {
  auto tensor = value;
  const auto rank = tensor->Dims().size();
  const auto row_stride =
      flatten_rows ? FlattenedStride(*tensor, rank - 1)
                   : std::optional<int64_t>(tensor->Strides()[rank - 2]);
  const auto column_stride = tensor->Strides().back();
  const auto batch = batch_count > 1 ? FlattenedStride(*tensor, rank - 2)
                                     : std::optional<int64_t>(0);
  const auto max_ld = std::numeric_limits<int>::max();
  const auto row_ld = rows == 1 ? columns : row_stride.value_or(0);
  const auto column_ld = columns == 1 ? rows : column_stride;
  const bool row_major = row_stride && (columns == 1 || column_stride == 1) &&
                         row_ld >= std::max<int64_t>(1, columns) &&
                         row_ld <= max_ld;
  const bool column_major = row_stride && (rows == 1 || *row_stride == 1) &&
                            column_ld >= std::max<int64_t>(1, rows) &&
                            column_ld <= max_ld;
  const bool valid_batch = batch && (batch_count == 1 || *batch > 0);
  if ((row_major || column_major) && valid_batch) {
    if (!tensor->IsContiguous()) {
      RecordStrideFeedback(kernel, index, *tensor, StridePath::kDirect,
                           "GEMM uses leading dimension and batch stride");
    }
    // The caller multiplies the transposes of the logical operands.
    return {tensor,
            row_major ? GemmTranspose::kNoTranspose : GemmTranspose::kTranspose,
            GemmDimension(row_major ? row_ld : column_ld), *batch};
  }
  RecordStrideFeedback(kernel, index, *tensor, StridePath::kMaterialized,
                       valid_batch ? "matrix strides are not representable"
                                   : "batch strides are not representable");
  return {tensor->ContiguousCopy(), GemmTranspose::kNoTranspose,
          GemmDimension(columns), batch_count > 1 ? rows * columns : 0};
}

}  // namespace infini_train::kernels::cuda
