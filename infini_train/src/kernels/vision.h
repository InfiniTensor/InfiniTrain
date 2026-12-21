#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define INFINI_VISION_INLINE __host__ __device__ inline
#else
#define INFINI_VISION_INLINE inline
#endif

namespace infini_train::kernels::vision {
struct PoolShape {
  int64_t h, w, oh, ow, kernel, stride, padding;
};

INFINI_VISION_INLINE void MaxPoolForward(PoolShape s, int64_t i, const float *x,
                                         float *y, int64_t *indices) {
  const auto oy = i / s.ow % s.oh;
  const auto ox = i % s.ow;
  const auto plane = i / (s.oh * s.ow) * s.h * s.w;
  const auto top = oy * s.stride - s.padding;
  const auto left = ox * s.stride - s.padding;
  int64_t best = -1;
  float value = 0;
  for (auto iy = top < 0 ? 0 : top; iy < top + s.kernel && iy < s.h; ++iy) {
    for (auto ix = left < 0 ? 0 : left; ix < left + s.kernel && ix < s.w;
         ++ix) {
      const auto index = plane + iy * s.w + ix;
      const float candidate = x[index];
      if (best < 0 || candidate > value || candidate != candidate) {
        best = index;
        value = candidate;
      }
    }
  }
  y[i] = value;
  indices[i] = best;
}

INFINI_VISION_INLINE float MaxPoolBackward(PoolShape s, int64_t i,
                                           const float *dy,
                                           const int64_t *indices) {
  const auto y = i / s.w % s.h + s.padding;
  const auto x = i % s.w + s.padding;
  const auto first_y = y < s.kernel ? 0 : (y - s.kernel) / s.stride + 1;
  const auto first_x = x < s.kernel ? 0 : (x - s.kernel) / s.stride + 1;
  const auto plane = i / (s.h * s.w) * s.oh * s.ow;
  float sum = 0;
  for (auto oy = first_y; oy < s.oh && oy <= y / s.stride; ++oy) {
    for (auto ox = first_x; ox < s.ow && ox <= x / s.stride; ++ox) {
      const auto index = plane + oy * s.ow + ox;
      if (indices[index] == i) sum += dy[index];
    }
  }
  return sum;
}

INFINI_VISION_INLINE float ReLU6Forward(float x) {
  if (x <= 0.0f) return 0.0f;
  if (x >= 6.0f) return 6.0f;
  return x;
}

INFINI_VISION_INLINE float ReLU6Backward(float y, float dy) {
  return y <= 0.0f || y >= 6.0f ? 0.0f : dy;
}
}  // namespace infini_train::kernels::vision

#undef INFINI_VISION_INLINE
