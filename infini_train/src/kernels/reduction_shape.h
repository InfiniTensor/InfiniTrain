#pragma once

#include <stdint.h>

#include <limits>
#include <vector>

#include "glog/logging.h"

namespace infini_train::kernels {
struct ReductionShape {
  int64_t outer;
  int64_t width;
  int64_t inner;
};

inline ReductionShape ReductionExtents(const std::vector<int64_t>& dims,
                                       int64_t axis) {
  CHECK_GE(axis, 0);
  CHECK_LT(axis, dims.size());
  auto product = [](int64_t left, int64_t right) {
    CHECK_GE(right, 0);
    if (right) {
      CHECK_LE(left, std::numeric_limits<int64_t>::max() / right)
          << "reduction product overflow";
    }
    return left * right;
  };
  ReductionShape shape{1, dims[axis], 1};
  for (int64_t index = 0; index < axis; ++index)
    shape.outer = product(shape.outer, dims[index]);
  for (int64_t index = axis + 1; index < dims.size(); ++index)
    shape.inner = product(shape.inner, dims[index]);
  product(product(shape.outer, shape.inner), shape.width);
  return shape;
}

inline int ReductionBlocks(int64_t count, int threads) {
  CHECK_GT(count, 0);
  CHECK_GT(threads, 0);
  const auto blocks = 1 + (count - 1) / threads;
  CHECK_LE(blocks, std::numeric_limits<int>::max()) << "reduction grid";
  return static_cast<int>(blocks);
}

#ifdef __CUDACC__
__host__ __device__
#endif
    inline int64_t
    ReductionIndex(uint32_t block, uint32_t threads, uint32_t lane) {
  return static_cast<int64_t>(block) * threads + lane;
}
}  // namespace infini_train::kernels
