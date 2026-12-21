#pragma once

#include <cstdint>

namespace infini_train::kernels::vision {
struct PoolShape {
  int64_t h, w, oh, ow, kernel, stride, padding;
};
}  // namespace infini_train::kernels::vision
