#pragma once

#include <cstdint>
#include <vector>

#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels {
struct ReductionShape {
  std::vector<int64_t> output_dims;
  int64_t outer = 1;
  int64_t length = 1;
  int64_t inner = 1;
};

inline ReductionShape GetReductionShape(const std::vector<int64_t> &dims,
                                        int64_t dim, bool keep_dim) {
  const auto axis = layout::WrapDim(dim, dims.size());
  ReductionShape shape{dims};
  if (dims.empty()) {
    return shape;  // A scalar has one value and retains its scalar shape.
  }
  const auto it = dims.begin() + axis;
  shape.outer = layout::NumElements({dims.begin(), it});
  shape.length = *it;
  shape.inner = layout::NumElements({it + 1, dims.end()});
  if (keep_dim) {
    shape.output_dims[axis] = 1;
  } else {
    shape.output_dims.erase(shape.output_dims.begin() + axis);
  }
  return shape;
}

}  // namespace infini_train::kernels
