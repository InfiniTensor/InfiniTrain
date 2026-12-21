#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infini_train::layout {

std::vector<int64_t> InferShape(const std::vector<int64_t> &requested,
                                size_t count);
std::optional<std::vector<int64_t>> ViewStrides(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &target);
bool HasBroadcast(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides);
size_t NumElements(const std::vector<int64_t> &sizes);
std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &sizes);
bool IsContiguous(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides);
// Number of elements from the first element through the last reachable element.
size_t StorageSpan(const std::vector<int64_t> &sizes,
                   const std::vector<int64_t> &strides);
// Relative to DataPtr(), which already includes the storage offset.
size_t ElementOffset(size_t index, const std::vector<int64_t> &sizes,
                     const std::vector<int64_t> &strides);

}  // namespace infini_train::layout
