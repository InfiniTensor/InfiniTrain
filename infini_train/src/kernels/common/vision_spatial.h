#pragma once

#include <cstdint>
#include <limits>

#include "infini_train/src/kernels/common/vision.h"

#ifdef __CUDACC__
#define INFINI_VISION_HD __host__ __device__
#else
#define INFINI_VISION_HD
#endif

namespace infini_train::kernels::vision {

INFINI_VISION_HD inline void Activate(ActivationArgs a, int64_t i) {
  const float x = a.x[i];
  if (a.dy) {
    // PyTorch threshold_backward preserves NaN gradients for ReLU but masks
    // the upper/lower boundary exactly for Hardtanh (ReLU6).
    a.out[i] = (x <= 0 || (a.clipped && x >= 6)) ? 0.0f : a.dy[i];
  } else {
    a.out[i] = x <= 0 ? 0 : ((a.clipped && x >= 6) ? 6 : x);
  }
}

INFINI_VISION_HD inline int64_t CeilDiv(int64_t n, int64_t d) {
  return (n + d - 1) / d;
}

INFINI_VISION_HD inline int64_t Max(int64_t a, int64_t b) {
  return a > b ? a : b;
}
INFINI_VISION_HD inline int64_t Min(int64_t a, int64_t b) {
  return a < b ? a : b;
}

INFINI_VISION_HD inline void PoolForwardAt(PoolArgs a, int64_t i) {
  const int64_t ox = i % a.ow, oy = (i / a.ow) % a.oh;
  const int64_t plane = i / (a.oh * a.ow);
  const int64_t y0 = a.average ? oy * a.h / a.oh : oy * a.stride - a.pad;
  const int64_t x0 = a.average ? ox * a.w / a.ow : ox * a.stride - a.pad;
  const int64_t y1 =
      a.average ? CeilDiv((oy + 1) * a.h, a.oh) : Min(y0 + a.k, a.h);
  const int64_t x1 =
      a.average ? CeilDiv((ox + 1) * a.w, a.ow) : Min(x0 + a.k, a.w);
  float best = -std::numeric_limits<float>::infinity();
  int64_t index = -1;
  double sum = 0;
  for (int64_t y = Max(0, y0); y < y1; ++y) {
    for (int64_t x = Max(0, x0); x < x1; ++x) {
      const int64_t pos = y * a.w + x;
      const float value = a.x[plane * a.h * a.w + pos];
      if (a.average) {
        sum += value;
      } else if (index < 0 || value > best || value != value) {
        best = value;
        index = pos;
      }
    }
  }
  if (a.average) {
    a.out[i] = static_cast<float>(sum / ((y1 - y0) * (x1 - x0)));
  } else {
    a.out[i] = best;
    a.indices[i] = index;
  }
}

// One writer per input also handles overlapping max/adaptive pooling windows.
INFINI_VISION_HD inline void PoolBackwardAt(PoolArgs a, int64_t i) {
  const int64_t x = i % a.w, y = (i / a.w) % a.h;
  const int64_t plane = i / (a.h * a.w);
  const int64_t first_y =
      a.average ? y * a.oh / a.h
                : Max(0, CeilDiv(Max(0, y + a.pad - a.k + 1), a.stride));
  const int64_t first_x =
      a.average ? x * a.ow / a.w
                : Max(0, CeilDiv(Max(0, x + a.pad - a.k + 1), a.stride));
  const int64_t end_y = a.average ? CeilDiv((y + 1) * a.oh, a.h)
                                  : Min(a.oh, (y + a.pad) / a.stride + 1);
  const int64_t end_x = a.average ? CeilDiv((x + 1) * a.ow, a.w)
                                  : Min(a.ow, (x + a.pad) / a.stride + 1);
  float sum = 0;
  for (int64_t oy = first_y; oy < end_y; ++oy) {
    for (int64_t ox = first_x; ox < end_x; ++ox) {
      const int64_t out = (plane * a.oh + oy) * a.ow + ox;
      if (a.average) {
        const int64_t height = CeilDiv((oy + 1) * a.h, a.oh) - oy * a.h / a.oh;
        const int64_t width = CeilDiv((ox + 1) * a.w, a.ow) - ox * a.w / a.ow;
        sum += a.dy[out] / static_cast<float>(height * width);
      } else if (a.indices[out] == y * a.w + x) {
        sum += a.dy[out];
      }
    }
  }
  a.out[i] = sum;
}

}  // namespace infini_train::kernels::vision

#undef INFINI_VISION_HD
