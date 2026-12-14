#pragma once

#include <cstdint>
#include <vector>

namespace infini_train::kernels::pooling {

struct Geometry {
  int64_t height;
  int64_t width;
  int64_t kernel;
  int64_t stride;
  int64_t padding;
};

inline std::vector<int64_t> OutputDims(const std::vector<int64_t> &dims,
                                       Geometry geometry) {
  return {dims[0], dims[1],
          (geometry.height + 2 * geometry.padding - geometry.kernel) /
                  geometry.stride +
              1,
          (geometry.width + 2 * geometry.padding - geometry.kernel) /
                  geometry.stride +
              1};
}

// Padding is excluded from the search. Equal values keep the first valid
// index, so overlapping windows route and accumulate gradients consistently.
#if defined(__CUDACC__)
__device__
#endif
inline int64_t MaxIndex(const float *input, int64_t output_index,
                        int64_t output_height, int64_t output_width,
                        Geometry geometry) {
  const auto plane = output_index / output_width / output_height;
  const auto row = output_index / output_width % output_height;
  const auto column = output_index % output_width;
  const auto row_begin = row * geometry.stride - geometry.padding;
  const auto column_begin = column * geometry.stride - geometry.padding;
  const auto plane_offset = plane * geometry.height * geometry.width;
  int64_t best = -1;
  for (int64_t kh = 0; kh < geometry.kernel; ++kh) {
    const auto ih = row_begin + kh;
    if (ih < 0 || ih >= geometry.height) {
      continue;
    }
    for (int64_t kw = 0; kw < geometry.kernel; ++kw) {
      const auto iw = column_begin + kw;
      if (iw < 0 || iw >= geometry.width) {
        continue;
      }
      const auto index = plane_offset + ih * geometry.width + iw;
      const float value = input[index];
      if (best < 0 || value > input[best] || value != value) {
        best = index;
      }
    }
  }
  return best;
}

}  // namespace infini_train::kernels::pooling
