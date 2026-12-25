#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
// A dense tensor needs no division. Small strided layouts fit in launch
// parameters.
struct IndexPlan {
  int rank;
  int64_t sizes[8], strides[8];
};

inline IndexPlan MakeIndexPlan(const Tensor &t) {
  IndexPlan plan{};
  if (t.IsContiguous()) return plan;
  CHECK_LE(t.Dims().size(), 8u);
  plan.rank = t.Dims().size();
  std::copy(t.Dims().begin(), t.Dims().end(), plan.sizes);
  std::copy(t.Strides().begin(), t.Strides().end(), plan.strides);
  return plan;
}

__device__ inline size_t PhysicalIndex(size_t x, const IndexPlan &plan) {
  if (!plan.rank) return x;
  size_t off = 0;
  for (int j = plan.rank - 1; j >= 0; --j) {
    off += x % plan.sizes[j] * plan.strides[j];
    x /= plan.sizes[j];
  }
  return off;
}
}  // namespace infini_train::kernels::cuda
