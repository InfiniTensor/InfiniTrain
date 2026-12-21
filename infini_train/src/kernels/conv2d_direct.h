#pragma once

#include <cstdint>

namespace infini_train::kernels::conv2d {
// NCHW inputs and OIHW weights, with I local to the output channel's group.
struct Shape {
  int64_t n, c, h, w, o, k, stride, pad, groups, oh, ow;
};
enum class Direction { kForward, kInput, kWeight, kBias };
}  // namespace infini_train::kernels::conv2d
