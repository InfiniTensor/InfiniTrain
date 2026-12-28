#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace infini_train {

struct CoalescedLayout {
  std::vector<int64_t> dims;
  std::vector<std::vector<int64_t>> strides_list;
};

// Computes the total number of elements for a tensor shape.
// Returns 1 for a 0-D scalar (empty dims) and 0 if any dimension is 0.
int64_t ComputeNumElements(const std::vector<int64_t> &dims);

// Computes standard C-contiguous (row-major) strides for the given shape.
std::vector<int64_t> ComputeContiguousStrides(const std::vector<int64_t> &dims);

// Returns true if (dims, strides) is C-contiguous (row-major).
// Size-1 dimensions are ignored; 0-element tensors are always contiguous.
bool IsContiguousLayout(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides);

// Resolves a requested view/reshape shape that may contain at most one -1.
std::vector<int64_t> InferViewShape(const std::vector<int64_t> &old_dims,
                                    const std::vector<int64_t> &requested_dims);

// Computes strides for a zero-copy View from (old_dims, old_strides) to
// new_dims using PyTorch's contiguous-chunk subspace algorithm.
// Returns std::nullopt if new_dims is incompatible with (old_dims, old_strides)
// and would require a copy.
std::optional<std::vector<int64_t>> ComputeViewStrides(
    const std::vector<int64_t> &old_dims,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &new_dims);

// Returns true if any dimension with size > 1 has stride == 0 (broadcasted).
bool HasBroadcastDim(const std::vector<int64_t> &dims,
                     const std::vector<int64_t> &strides);

// Returns true if multiple logical indices may map to the same storage element
// (e.g., stride == 0 on a dim with size > 1, or overlapping stride windows).
bool HasInternalOverlap(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides);

// Computes the broadcasted shape of two shapes following NumPy/PyTorch rules.
std::vector<int64_t> ComputeBroadcastShape(const std::vector<int64_t> &dims_a,
                                           const std::vector<int64_t> &dims_b);

// Expands (src_dims, src_strides) to target_dims by inserting stride-0
// dimensions where src_dim == 1 or for leading new dimensions.
std::vector<int64_t> ComputeBroadcastStrides(
    const std::vector<int64_t> &src_dims,
    const std::vector<int64_t> &src_strides,
    const std::vector<int64_t> &target_dims);

// Drops size-1 dimensions and merges adjacent dimensions that are contiguous
// (or jointly broadcasted with stride == 0) across all tensors in strides_list.
CoalescedLayout CoalesceDimensions(
    const std::vector<int64_t> &dims,
    const std::vector<std::vector<int64_t>> &strides_list);

// Computes the maximum element index accessed by a non-empty strided tensor.
// Returns storage_offset if the tensor has 0 elements.
int64_t ComputeMaxElementIndex(const std::vector<int64_t> &dims,
                               const std::vector<int64_t> &strides,
                               int64_t storage_offset);

// Formats a shape or stride vector as "[d0, d1, ...]" for diagnostics.
std::string FormatInt64Vector(const std::vector<int64_t> &vec);

// Describes whether a 2D strided matrix (rows x cols) can be consumed directly
// by a column-major BLAS/cuBLAS GEMM call without copying.
struct BlasMatrixLayout {
  bool supported = false;
  // True when col_stride == 1 (or cols == 1) and row_stride >= max(cols, 1);
  // in column-major BLAS this represents the transposed matrix with leading
  // dimension ld = row_stride (or max(cols, 1) when rows == 1).
  // False when row_stride == 1 (or rows == 1) and col_stride >= max(rows, 1);
  // in column-major BLAS this represents the matrix directly with ld =
  // col_stride (or max(rows, 1) when cols == 1).
  bool is_row_major = true;
  int64_t ld = 1;
};

BlasMatrixLayout InspectBlasMatrixLayout(int64_t rows, int64_t cols,
                                         int64_t row_stride,
                                         int64_t col_stride);

// Checks whether a multi-dimensional batch prefix (batch_dims, batch_strides)
// can be represented by a single uniform batch stride for strided batched GEMM.
// Returns std::nullopt when batch strides are non-uniform.
std::optional<int64_t> InspectUniformBatchStride(
    const std::vector<int64_t> &batch_dims,
    const std::vector<int64_t> &batch_strides);

}  // namespace infini_train
