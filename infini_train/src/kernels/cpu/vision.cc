#include <stddef.h>
#ifdef INFINI_USE_MKL_AVX2
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using T = std::shared_ptr<Tensor>;
using Ts = std::vector<T>;
using Shape = std::vector<int64_t>;
float *Ptr(const T &t) { return static_cast<float *>(t->DataPtr()); }
T FloatTensor(const Shape &dims) {
  return std::make_shared<Tensor>(dims, DataType::kFLOAT32);
}
void CheckImage(const T &x) {
  CHECK(!x->is_nhwc());
  CHECK(x->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(x->Dims().size(), 4);
  for (auto size : x->Dims()) CHECK_GT(size, 0);
}

// Match the backend's reduction tree and preserve rounding at ReLU
// boundaries. Only affine expressions use FMA on x86, never the dot sum.
#ifdef INFINI_USE_MKL_AVX2
constexpr int kBnLanes = 8;
float Affine(float x, float a, float b) { return std::fma(x, a, b); }
#else
constexpr int kBnLanes = 4;
float Affine(float x, float a, float b) { return x * a + b; }
#endif
float LaneSum(float (&values)[kBnLanes]) {
  for (int stride = kBnLanes / 2; stride > 0; stride /= 2)
    for (int i = 0; i < stride; ++i) values[i] += values[i + stride];
  return values[0];
}

template <bool Activate, bool Residual = false>
Ts BatchNormForwardImpl(T x, T scale, T bias, T running_mean, T running_var,
                        bool train, double eps, float momentum, float cap = 0.f,
                        const T &skip = nullptr) {
  CheckImage(x);
  const auto &s = x->Dims();
  const int n = s[0], channels = s[1], spatial = s[2] * s[3],
            count = n * spatial;
  CHECK_EQ(scale->NumElements(), channels);
  CHECK(!train || count > 1);
  auto mean = FloatTensor({channels}), inv = FloatTensor({channels}),
       y = FloatTensor(s);
  auto *x_data = Ptr(x);
  auto *scale_data = Ptr(scale);
  auto *bias_data = Ptr(bias);
  auto *running_mean_data = Ptr(running_mean);
  auto *running_var_data = Ptr(running_var);
  auto *mean_data = Ptr(mean);
  auto *inv_data = Ptr(inv);
  auto *y_data = Ptr(y);
  const auto *branch = Residual ? Ptr(skip) : nullptr;
  // Process adjacent channels together on small planes to make each
  // pass over the sample batch touch a short contiguous range.
  constexpr int kGroup = 8;
  const int block = spatial <= 64 ? kGroup : 1;
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (x->NumElements() > 16384)
#endif
  for (int first = 0; first < channels; first += block) {
    const int span = std::min(block, channels - first);
    double sums[kGroup] = {}, squares[kGroup] = {};
    if (train) {
      for (int b = 0; b < n; ++b)
        for (int l = 0; l < span; ++l) {
          auto *row = x_data + (b * channels + first + l) * spatial;
          double sum = sums[l];
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp simd reduction(+ : sum)
#endif
          for (int j = 0; j < spatial; ++j) sum += row[j];
          sums[l] = sum;
        }
      for (int l = 0; l < span; ++l) mean_data[first + l] = sums[l] / count;
      for (int b = 0; b < n; b++)
        for (int l = 0; l < span; l++) {
          auto *row = x_data + (b * channels + first + l) * spatial;
          double ss = squares[l];
          float m = mean_data[first + l];
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp simd reduction(+ : ss)
#endif
          for (int j = 0; j < spatial; ++j) {
            float d = row[j] - m;
            ss += d * d;
          }
          squares[l] = ss;
        }
    }
    float a[kGroup], offset[kGroup];
    for (int l = 0; l < span; l++) {
      int c = first + l;
      float var = running_var_data[c];
      if (train) {
        float ss = float(squares[l]);
        var = ss / count;
        running_mean_data[c] =
            (1 - momentum) * running_mean_data[c] + momentum * mean_data[c];
        running_var_data[c] = (1 - momentum) * running_var_data[c] +
                              double(momentum) * (ss / (count - 1));
      } else
        mean_data[c] = running_mean_data[c];
      float invstd = train ? float(1.0 / std::sqrt(double(var) + eps))
                           : 1.f / std::sqrt(var + float(eps));
      inv_data[c] = invstd;
      a[l] = invstd * scale_data[c];
      offset[l] = Affine(-mean_data[c], a[l], bias_data[c]);
    }
    for (int b = 0; b < n; ++b)
      for (int l = 0; l < span; ++l) {
        int start = (b * channels + first + l) * spatial;
        for (int j = start; j < start + spatial; ++j) {
          float v = Affine(x_data[j], a[l], offset[l]);
          if constexpr (Residual) v += branch[j];
          if constexpr (Activate) v = std::clamp(v, 0.f, cap);
          y_data[j] = v;
        }
      }
  }
  return {y, mean, inv};
}
Ts BatchNorm2dForward(T x, T scale, T bias, T rm, T rv, bool train, double eps,
                      float momentum) {
  return BatchNormForwardImpl<false>(x, scale, bias, rm, rv, train, eps,
                                     momentum);
}

template <bool Activate, bool Residual = false>
Ts BatchNormBackwardImpl(T x, T scale, T mean, T inv, T dy, bool train,
                         const T &activation = nullptr, float cap = 0.f) {
  auto &s = x->Dims();
  const int n = s[0], channels = s[1], spatial = s[2] * s[3],
            count = n * spatial;
  auto dx = FloatTensor(s), dw = FloatTensor({channels}),
       db = FloatTensor({channels});
  auto *x_data = Ptr(x);
  auto *dy_data = Ptr(dy);
  auto *scale_data = Ptr(scale);
  auto *mean_data = Ptr(mean);
  auto *inv_data = Ptr(inv);
  auto *dx_data = Ptr(dx);
  // Save the masked gradient directly in its final destination. Without
  // a residual it can be overwritten in place during normalization.
  T skip = Residual ? FloatTensor(s) : nullptr;
  const auto *act = Activate ? Ptr(activation) : nullptr;
  auto *pre = Residual ? Ptr(skip) : (Activate ? dx_data : dy_data);
  auto *dw_data = Ptr(dw);
  auto *db_data = Ptr(db);
  // Scan adjacent channels together on short planes. The sample order
  // and the reduction within each channel remain unchanged.
  constexpr int kGroup = 8;
  const int block = spatial <= 64 ? kGroup : 1;
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (x->NumElements() > 16384)
#endif
  for (int first = 0; first < channels; first += block) {
    const int span = std::min(block, channels - first);
    double sum[kGroup] = {}, centered_sum[kGroup] = {};
    for (int b = 0; b < n; ++b)
      for (int local = 0; local < span; ++local) {
        int c = first + local;
        const float m = mean_data[c];
        int off = (b * channels + c) * spatial;
        // On AVX2, apply the activation and accumulate in a single pass.
        // Keep the scalar tail and the portable path on the same mask.
        // Accumulate each spatial plane in FP32 lanes, then combine samples
        // in FP64 to retain small channelwise gradients after cancellation.
        float sums[kBnLanes] = {}, dots[kBnLanes] = {};
        int j = 0;
#ifdef INFINI_USE_MKL_AVX2
        __m256 sg = _mm256_setzero_ps(), sd = sg;
        const auto mu = _mm256_set1_ps(m);
        for (; j + kBnLanes <= spatial; j += kBnLanes) {
          const int i = off + j;
          __m256 g = _mm256_loadu_ps(dy_data + i);
          if constexpr (Activate) {
            auto v = _mm256_loadu_ps(act + i);
            auto bits = _mm256_and_ps(
                _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GT_OQ),
                _mm256_cmp_ps(v, _mm256_set1_ps(cap), _CMP_LT_OQ));
            g = _mm256_and_ps(g, bits);
          }
          if constexpr (Activate || Residual) _mm256_storeu_ps(pre + i, g);
          sg = _mm256_add_ps(sg, g);
          sd = _mm256_add_ps(
              sd,
              _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x_data + i), mu), g));
        }
        _mm256_storeu_ps(sums, sg);
        _mm256_storeu_ps(dots, sd);
#endif
        if constexpr (Activate) {
          for (int k = off + j; k < off + spatial; ++k)
            pre[k] = (act[k] > 0.f && act[k] < cap) ? dy_data[k] : 0.f;
        } else if constexpr (Residual) {
          std::copy_n(dy_data + off + j, spatial - j, pre + off + j);
        }
#ifndef INFINI_USE_MKL_AVX2
        for (; j + kBnLanes <= spatial; j += kBnLanes) {
          for (int lane = 0; lane < kBnLanes; ++lane) {
            int i = off + j + lane;
            float g = pre[i];
            sums[lane] += g;
            dots[lane] += (x_data[i] - m) * g;
          }
        }
#endif
        for (int lane = 0; j < spatial; ++j, ++lane) {
          float g = pre[off + j];
          sums[lane] += g;
          dots[lane] += (x_data[off + j] - m) * g;
        }
        sum[local] += LaneSum(sums);
        centered_sum[local] += LaneSum(dots);
      }
    float avg[kGroup], project[kGroup];
    for (int local = 0; local < span; ++local) {
      int c = first + local;
      float iv = inv_data[c];
      db_data[c] = sum[local];
      dw_data[c] = centered_sum[local] * iv;
      avg[local] = train ? sum[local] / count : 0;
      project[local] = train ? float(centered_sum[local]) * iv * iv / count : 0;
    }
    for (int b = 0; b < n; ++b)
      for (int local = 0; local < span; ++local) {
        int c = first + local;
        const float m = mean_data[c], iv = inv_data[c];
        int off = (b * channels + c) * spatial;
        for (int j = off; j < off + spatial; ++j)
          dx_data[j] =
              Affine(m - x_data[j], project[local], pre[j] - avg[local]) * iv *
              scale_data[c];
      }
  }
  if constexpr (Residual) return {dx, dw, db, skip};
  return {dx, dw, db};
}
Ts BatchNorm2dBackward(T x, T scale, T mean, T inv, T dy, bool train,
                       double /*eps*/) {
  return BatchNormBackwardImpl<false>(x, scale, mean, inv, dy, train);
}
T ReluForward(T x, float cap) {
  CHECK(x->Dtype() == DataType::kFLOAT32);
  auto y = FloatTensor(x->Dims());
  y->set_nhwc(x->is_nhwc());
  auto *x_data = Ptr(x);
  auto *y_data = Ptr(y);
  const size_t elements = x->NumElements();
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (elements > 16384)
#endif
  for (size_t i = 0; i < elements; ++i)
    y_data[i] = std::clamp(x_data[i], 0.f, cap);
  return y;
}
T ReluBackward(T y, T dy, float cap) {
  auto dx = FloatTensor(y->Dims());
  dx->set_nhwc(y->is_nhwc());
  auto *dy_data = Ptr(dy);
  auto *y_data = Ptr(y);
  auto *dx_data = Ptr(dx);
  const size_t elements = y->NumElements();
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (elements > 16384)
#endif
  for (size_t i = 0; i < elements; ++i)
    dx_data[i] = y_data[i] > 0 && y_data[i] < cap ? dy_data[i] : 0.f;
  return dx;
}
Ts MaxPool2dForward(T x, int kernel, int stride, int pad) {
  CheckImage(x);
  auto &s = x->Dims();
  int h = s[2], w = s[3];
  CHECK_GE(h + 2 * pad, kernel);
  CHECK_GE(w + 2 * pad, kernel);
  int oh = (h + 2 * pad - kernel) / stride + 1,
      ow = (w + 2 * pad - kernel) / stride + 1;
  Shape shape{s[0], s[1], oh, ow};
  auto y = FloatTensor(shape),
       index = std::make_shared<Tensor>(shape, DataType::kINT64);
  auto *x_data = Ptr(x);
  auto *y_data = Ptr(y);
  for (int plane = 0; plane < s[0] * s[1]; ++plane)
    for (int oy = 0; oy < oh; ++oy)
      for (int ox = 0; ox < ow; ++ox) {
        int sy = oy * stride - pad, sx = ox * stride - pad;
        int64_t best = -1;
        float max = -std::numeric_limits<float>::infinity();
        for (int iy = std::max(0, sy); iy < std::min(h, sy + kernel); ++iy)
          for (int ix = std::max(0, sx); ix < std::min(w, sx + kernel); ++ix) {
            int64_t pos = (plane * h + iy) * w + ix;
            float v = x_data[pos];
            if (best < 0 || v > max || std::isnan(v)) {
              best = pos;
              max = v;
            }
          }
        auto j = (plane * oh + oy) * ow + ox;
        y_data[j] = max;
        static_cast<int64_t *>(index->DataPtr())[j] = best;
      }
  return {y, index};
}
T MaxPool2dBackward(T dy, T index, Shape shape, int /*kernel*/, int /*stride*/,
                    int /*padding*/) {
  auto dx = FloatTensor(shape);
  dx->Fill(0.f);
  auto *dx_data = Ptr(dx);
  auto *dy_data = Ptr(dy);
  auto *indices = static_cast<const int64_t *>(index->DataPtr());
  for (size_t i = 0; i < dy->NumElements(); ++i)
    dx_data[indices[i]] += dy_data[i];
  return dx;
}
// Accumulate independent FP32 lanes before the final scalar reduction. On
// the CIFAR feature maps this also agrees with ATen's contiguous ARM sum.
float SpatialSum(const float *row, int size) {
  std::array<float, 32> partial{};
  int i = 0;
  for (; i + 32 <= size; i += 32)
    for (int j = 0; j < 32; ++j) partial[j] += row[i + j];
  for (; i + 8 <= size; i += 8)
    for (int j = 0; j < 8; ++j) partial[j] += row[i + j];
  for (int block = 8; block < 32; block += 8)
    for (int j = 0; j < 8; ++j) partial[j] += partial[block + j];
  float total = std::accumulate(row + i, row + size, 0.f);
  return std::accumulate(partial.begin(), partial.begin() + 8, total);
}
T GlobalAvgForward(T x) {
  CheckImage(x);
  auto &s = x->Dims();
  int spatial = s[2] * s[3];
  auto y = FloatTensor({s[0], s[1], 1, 1});
  for (int i = 0; i < s[0] * s[1]; ++i) {
    auto *row = Ptr(x) + i * spatial;
    Ptr(y)[i] = SpatialSum(row, spatial) / spatial;
  }
  return y;
}
T GlobalAvgBackward(T dy, Shape shape) {
  auto dx = FloatTensor(shape);
  int spatial = shape[2] * shape[3];
  for (size_t i = 0; i < dy->NumElements(); ++i)
    std::fill_n(Ptr(dx) + i * spatial, spatial, Ptr(dy)[i] / spatial);
  return dx;
}
T FusedAddReluForward(T a, T b) {
  CHECK(a->Dims() == b->Dims() && a->Dtype() == DataType::kFLOAT32 &&
        b->Dtype() == DataType::kFLOAT32);
  auto y = FloatTensor(a->Dims());
  const float *ap = Ptr(a), *bp = Ptr(b);
  float *yp = Ptr(y);
  const size_t elements = a->NumElements();
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (elements > 16384)
#endif
  for (size_t i = 0; i < elements; ++i) {
    float v = ap[i] + bp[i];
    yp[i] = v > 0.f ? v : 0.f;
  }
  return y;
}
Ts FusedAddReluBackward(T y, T dy) {
  auto da = FloatTensor(y->Dims());
  auto db = FloatTensor(y->Dims());
  const float *yp = Ptr(y), *gp = Ptr(dy);
  float *ap = Ptr(da), *bp = Ptr(db);
  const size_t elements = y->NumElements();
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for schedule(static) if (elements > 16384)
#endif
  for (size_t i = 0; i < elements; ++i) {
    float g = yp[i] > 0.f ? gp[i] : 0.f;
    ap[i] = g;
    bp[i] = g;
  }
  return {da, db};
}
Ts FusedBnReluForward(T x, T scale, T bias, T rm, T rv, T counter, bool train,
                      double eps, float momentum, float cap) {
  if (train && counter) ++*static_cast<int64_t *>(counter->DataPtr());
  return BatchNormForwardImpl<true>(x, scale, bias, rm, rv, train, eps,
                                    momentum, cap);
}
Ts FusedBnAddForward(T x, T scale, T bias, T rm, T rv, T counter, bool train,
                     double eps, float momentum, float cap, T skip,
                     bool activate) {
  if (train && counter) ++*static_cast<int64_t *>(counter->DataPtr());
  if (!activate)
    return BatchNormForwardImpl<false, true>(x, scale, bias, rm, rv, train, eps,
                                             momentum, cap, skip);
  return BatchNormForwardImpl<true, true>(x, scale, bias, rm, rv, train, eps,
                                          momentum, cap, skip);
}
template <bool Residual>
Ts FusedBnReluBackward(T x, T scale, T mean, T inv, T y_act, T dy, bool train,
                       double /*eps*/, float cap) {
  return BatchNormBackwardImpl<true, Residual>(x, scale, mean, inv, dy, train,
                                               y_act, cap);
}
Ts FusedBnAddBackward(T x, T scale, T mean, T inv, T act, T dy, bool train,
                      double eps, float cap, bool activate) {
  if (activate)
    return FusedBnReluBackward<true>(x, scale, mean, inv, act, dy, train, eps,
                                     cap);
  return BatchNormBackwardImpl<false, true>(x, scale, mean, inv, dy, train);
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dForward,
                BatchNorm2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dBackward,
                BatchNorm2dBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReluForward, ReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReluBackward, ReluBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dForward, MaxPool2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dBackward, MaxPool2dBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, GlobalAvgForward, GlobalAvgForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, GlobalAvgBackward, GlobalAvgBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedAddReluForward,
                FusedAddReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedAddReluBackward,
                FusedAddReluBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnReluForward,
                FusedBnReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnAddForward, FusedBnAddForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnReluBackward,
                FusedBnReluBackward<false>)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnAddBackward,
                FusedBnAddBackward)
}  // namespace infini_train::kernels::cpu
