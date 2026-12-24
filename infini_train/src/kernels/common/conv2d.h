#pragma once

#include <cstdint>
#include <vector>

namespace infini_train::kernels {
// Validated NCHW cross-correlation geometry shared by both backends.
struct Conv2dGeometry {
  int64_t n, ci, co, h, w, kh, kw, oh, ow, stride, padding, groups;
  int64_t ci_group, co_group, spatial, input_spatial, k;
  bool pointwise, depthwise;

  Conv2dGeometry(const std::vector<int64_t> &input,
                 const std::vector<int64_t> &weight, int64_t stride_value,
                 int64_t padding_value, int64_t group_value);
  std::vector<int64_t> OutputDims() const;
};
}  // namespace infini_train::kernels
