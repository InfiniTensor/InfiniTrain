#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define INFINI_CONV_INLINE __host__ __device__ inline
#else
#define INFINI_CONV_INLINE inline
#endif

namespace infini_train::kernels::conv2d {
// NCHW inputs and OIHW weights, with I local to the output channel's group.
struct Shape {
  int64_t n, c, h, w, o, k, stride, pad, groups, oh, ow;
};
enum class Direction { kForward, kInput, kWeight, kBias };

INFINI_CONV_INLINE float Forward(Shape s, int64_t idx, const float *x,
                                 const float *weight, const float *bias) {
  const auto ox = idx % s.ow, oy = idx / s.ow % s.oh;
  const auto oc = idx / (s.ow * s.oh) % s.o, n = idx / (s.ow * s.oh * s.o);
  const auto cg = s.c / s.groups, first = oc / (s.o / s.groups) * cg;
  float sum = bias ? bias[oc] : 0.0f;
  for (int64_t ic = 0; ic < cg; ++ic) {
    for (int64_t ky = 0; ky < s.k; ++ky) {
      const auto iy = oy * s.stride - s.pad + ky;
      if (iy < 0 || iy >= s.h) continue;
      for (int64_t kx = 0; kx < s.k; ++kx) {
        const auto ix = ox * s.stride - s.pad + kx;
        if (ix >= 0 && ix < s.w) {
          sum += x[((n * s.c + first + ic) * s.h + iy) * s.w + ix] *
                 weight[((oc * cg + ic) * s.k + ky) * s.k + kx];
        }
      }
    }
  }
  return sum;
}

INFINI_CONV_INLINE float InputGrad(Shape s, int64_t idx, const float *dy,
                                   const float *weight) {
  const auto ix = idx % s.w, iy = idx / s.w % s.h;
  const auto ic = idx / (s.w * s.h) % s.c, n = idx / (s.w * s.h * s.c);
  const auto cg = s.c / s.groups, og = s.o / s.groups, first = ic / cg * og;
  float sum = 0.0f;
  for (int64_t oc = first; oc < first + og; ++oc) {
    for (int64_t ky = 0; ky < s.k; ++ky) {
      const auto y = iy + s.pad - ky;
      if (y < 0 || y % s.stride || y / s.stride >= s.oh) continue;
      for (int64_t kx = 0; kx < s.k; ++kx) {
        const auto x = ix + s.pad - kx;
        if (x >= 0 && x % s.stride == 0 && x / s.stride < s.ow) {
          sum +=
              dy[((n * s.o + oc) * s.oh + y / s.stride) * s.ow + x / s.stride] *
              weight[((oc * cg + ic % cg) * s.k + ky) * s.k + kx];
        }
      }
    }
  }
  return sum;
}

INFINI_CONV_INLINE float WeightGrad(Shape s, int64_t idx, const float *x,
                                    const float *dy) {
  const auto kx = idx % s.k, ky = idx / s.k % s.k;
  const auto cg = s.c / s.groups, oc = idx / (s.k * s.k * cg);
  const auto ic = oc / (s.o / s.groups) * cg + idx / (s.k * s.k) % cg;
  float sum = 0.0f;
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t oy = 0; oy < s.oh; ++oy) {
      const auto iy = oy * s.stride - s.pad + ky;
      if (iy < 0 || iy >= s.h) continue;
      for (int64_t ox = 0; ox < s.ow; ++ox) {
        const auto ix = ox * s.stride - s.pad + kx;
        if (ix >= 0 && ix < s.w) {
          sum += x[((n * s.c + ic) * s.h + iy) * s.w + ix] *
                 dy[((n * s.o + oc) * s.oh + oy) * s.ow + ox];
        }
      }
    }
  }
  return sum;
}

template <Direction D>
INFINI_CONV_INLINE float Element(Shape s, int64_t i, const float *a,
                                 const float *b, const float *bias) {
  if constexpr (D == Direction::kForward) return Forward(s, i, a, b, bias);
  if constexpr (D == Direction::kInput) return InputGrad(s, i, a, b);
  if constexpr (D == Direction::kWeight) return WeightGrad(s, i, a, b);
  float sum = 0.0f;
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t p = 0; p < s.oh * s.ow; ++p)
      sum += a[(n * s.o + i) * s.oh * s.ow + p];
  }
  return sum;
}
}  // namespace infini_train::kernels::conv2d
#undef INFINI_CONV_INLINE
