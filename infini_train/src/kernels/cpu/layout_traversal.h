#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "infini_train/include/layout.h"

namespace infini_train::layout {

template <typename Visitor>
void ForEachRow(const std::vector<int64_t> &dims, Visitor visit) {
  const auto count = Numel(dims);
  if (!count) return;
  const size_t width = dims.empty() ? 1 : dims.back();
  for (size_t row = 0; row < count; row += width) visit(row, width);
}

// Visit logical rows in order, resolving the outer coordinates only once per
// row. The innermost offset is affine even for transpose, slice and expand.
template <typename Visitor>
void ForEachOffset(const std::vector<int64_t> &dims,
                   const std::vector<int64_t> &strides, Visitor visit) {
  const size_t stride = dims.empty() ? 0 : strides.back();
  ForEachRow(dims, [&](size_t row, size_t width) {
    const auto base = Offset(row, dims, strides);
    for (size_t column = 0; column < width; ++column)
      visit(row + column, base + column * stride);
  });
}

}  // namespace infini_train::layout
