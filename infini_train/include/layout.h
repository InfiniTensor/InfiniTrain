#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infini_train::layout {

std::vector<int64_t> BroadcastShape(const std::vector<int64_t> &a,
                                    const std::vector<int64_t> &b);

enum class MaskMode { kLead, kTail };

// A mask can broadcast along either end. Prefer trailing axes if both match.
MaskMode DecideMaskMode(const std::vector<int64_t> &input,
                        const std::vector<int64_t> &mask);

// Output shape for a positive-step slice with normalized bounds.
std::vector<int64_t> SliceShape(const std::vector<int64_t> &dims,
                                const std::vector<int64_t> &starts,
                                const std::vector<int64_t> &ends,
                                const std::vector<int64_t> &steps);

size_t Numel(const std::vector<int64_t> &dims);

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &dims);

int64_t NormalizeDim(int64_t dim, size_t rank);

size_t Offset(size_t index, const std::vector<int64_t> &dims,
              const std::vector<int64_t> &strides);

}  // namespace infini_train::layout
