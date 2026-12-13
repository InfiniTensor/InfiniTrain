#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "infini_train/include/common/stride_meta.h"

namespace infini_train {
class Tensor;

namespace utils {

enum class MemOverlap {
  kNo,
  kYes,
  kTooHard,
};

enum class MemOverlapStatus {
  kFull,
  kPartial,
  kNo,
  kTooHard,
};

struct BlasMatrixLayout {
  bool valid = false;
  bool is_col_major = false;
  int64_t ld = 0;
  int64_t batch_count = 1;
  int64_t batch_stride = 0;
  bool has_nested_batches = false;
};

size_t ComputeNumElements(const std::vector<int64_t> &sizes);

std::vector<int64_t> ComputeDefaultStrides(const std::vector<int64_t> &sizes);

bool ComputeContiguous(const std::vector<int64_t> &sizes,
                       const std::vector<int64_t> &strides);

bool ComputeNonOverlappingAndDense(const std::vector<int64_t> &sizes,
                                   const std::vector<int64_t> &strides);

// Resolves target shape (allowing at most one -1) and returns compatible
// zero-copy view strides, or std::nullopt when view requires a copy.
std::optional<std::pair<std::vector<int64_t>, std::vector<int64_t>>>
ComputeViewStrides(const std::vector<int64_t> &old_sizes,
                   const std::vector<int64_t> &old_strides,
                   const std::vector<int64_t> &raw_new_sizes);

// Resolves target shape (allowing at most one -1) without checking stride
// compatibility.
std::vector<int64_t> InferViewShape(size_t old_numel,
                                    const std::vector<int64_t> &raw_new_sizes);

// Infers expanded sizes and strides (with stride == 0 on broadcast dims).
std::pair<std::vector<int64_t>, std::vector<int64_t>> InferExpandGeometry(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &target_sizes);

MemOverlap HasInternalOverlap(const Tensor &tensor);

void AssertNoInternalOverlap(const Tensor &tensor);

MemOverlapStatus GetOverlapStatus(const Tensor &a, const Tensor &b);

BlasMatrixLayout TryExtractBlasLayout(const Tensor &tensor);

common::StrideMeta BuildStrideMeta(const std::vector<int64_t> &sizes,
                                   const std::vector<int64_t> &strides);

common::StridedCopyMeta BuildStridedCopyMeta(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &dst_strides,
    const std::vector<int64_t> &src_strides);

}  // namespace utils
}  // namespace infini_train
