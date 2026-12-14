#pragma once

#include <cstdint>
#include <vector>

#include "infini_train/include/common/conv2d_options.h"

namespace infini_train::kernels::conv2d {

struct Geometry {
  int64_t channels_per_group;
  int64_t outputs_per_group;
  int64_t input_height;
  int64_t input_width;
  int64_t kernel_height;
  int64_t kernel_width;
  int64_t stride;
  int64_t padding;
};

inline Geometry MakeGeometry(const std::vector<int64_t> &x,
                             const std::vector<int64_t> &w,
                             Conv2dOptions options) {
  return {w[1], w[0] / options.groups, x[2],           x[3], w[2],
          w[3], options.stride,        options.padding};
}

inline std::vector<int64_t> OutputDims(const std::vector<int64_t> &x,
                                       const std::vector<int64_t> &w,
                                       Conv2dOptions options) {
  return {x[0], w[0], (x[2] + 2 * options.padding - w[2]) / options.stride + 1,
          (x[3] + 2 * options.padding - w[3]) / options.stride + 1};
}

// Iterate one output window, omitting implicit zero padding.
template <typename Product>
#if defined(__CUDACC__)
__device__
#endif
    inline void
    VisitProducts(Geometry shape, int64_t batch_channel, int64_t out_channel,
                  int64_t out_row, int64_t out_column, Product product) {
  const auto input_base = batch_channel + out_channel /
                                              shape.outputs_per_group *
                                              shape.channels_per_group;
  const auto row_start = out_row * shape.stride - shape.padding;
  const auto column_start = out_column * shape.stride - shape.padding;
  for (int64_t ic = 0; ic < shape.channels_per_group; ++ic) {
    for (int64_t kh = 0; kh < shape.kernel_height; ++kh) {
      const auto ih = row_start + kh;
      if (ih < 0 || ih >= shape.input_height) {
        continue;
      }
      for (int64_t kw = 0; kw < shape.kernel_width; ++kw) {
        const auto iw = column_start + kw;
        if (iw < 0 || iw >= shape.input_width) {
          continue;
        }
        const auto xi =
            ((input_base + ic) * shape.input_height + ih) * shape.input_width +
            iw;
        const auto wi = ((out_channel * shape.channels_per_group + ic) *
                             shape.kernel_height +
                         kh) *
                            shape.kernel_width +
                        kw;
        product(xi, wi);
      }
    }
  }
}

}  // namespace infini_train::kernels::conv2d
