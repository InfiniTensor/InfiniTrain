#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#include <omp.h>
#endif

#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#elif defined(INFINI_USE_MKL_AVX2)
#include <type_traits>

#include <immintrin.h>
#include <mkl_cblas.h>
#else
#include "Eigen/Dense"
#endif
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

void Gemm(bool ta, bool tb, int m, int n, int k, const float *a, const float *b,
          float beta, float *c) {
#if defined(__APPLE__) || defined(INFINI_USE_MKL_AVX2)
  cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
              tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, ta ? m : k, b,
              tb ? k : n, beta, c, n);
#else
  using Matrix =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const Matrix> lhs(a, ta ? k : m, ta ? m : k),
      rhs(b, tb ? n : k, tb ? k : n);
  Eigen::Map<Matrix> target(c, m, n);
  if (beta == 0) target.setZero();
  if (ta)
    target.noalias() += lhs.transpose() * rhs;
  else if (tb)
    target.noalias() += lhs * rhs.transpose();
  else
    target.noalias() += lhs * rhs;
#endif
}

struct ConvShape {
  int n, ic, h, w, oc, kh, kw, oh, ow, icg, ocg, stride, pad, groups;
  ConvShape(const T &x, const T &weight, int step, int padding, int count)
      : stride(step), pad(padding), groups(count) {
    CHECK(!x->is_nhwc() && !weight->is_nhwc());
    CHECK(x->Dtype() == DataType::kFLOAT32 &&
          weight->Dtype() == DataType::kFLOAT32);
    CHECK_EQ(x->Dims().size(), 4);
    CHECK_EQ(weight->Dims().size(), 4);
    auto &s = x->Dims();
    auto &f = weight->Dims();
    n = s[0];
    ic = s[1];
    h = s[2];
    w = s[3];
    oc = f[0];
    kh = f[2];
    kw = f[3];
    CHECK_EQ(ic, groups * f[1]);
    CHECK_EQ(oc % groups, 0);
    CHECK_GE(h + 2 * pad, kh);
    CHECK_GE(w + 2 * pad, kw);
    oh = (h + 2 * pad - kh) / stride + 1;
    ow = (w + 2 * pad - kw) / stride + 1;
    icg = ic / groups;
    ocg = oc / groups;
  }
  bool Padded3x3() const {
    return kh == 3 && kw == 3 && pad == 1 && stride == 1 && h >= 2 && w >= 2;
  }
  bool Direct() const { return kh == 1 && kw == 1 && pad == 0 && stride == 1; }
};

// Unit stride with symmetric padding maps each tap to a shifted
// image plane. Copy the valid run, then clear the wrapped row ends.
void PaddedColumns(const float *image, float *output, const ConvShape &s,
                   int pitch, int start = 0, int length = 0) {
  int area = s.h * s.w;
  if (!length) length = area;
  for (int c = 0; c < s.icg; ++c, image += area)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        auto *columns =
            output + (size_t(c) * 9 + (dy + 1) * 3 + (dx + 1)) * pitch;
        int offset = start + dy * s.w + dx;
        int begin = std::max(0, -offset), end = std::min(length, area - offset);
        std::fill_n(columns, begin, 0.f);
        std::copy(image + (begin + offset), image + (end + offset),
                  columns + begin);
        std::fill(columns + end, columns + length, 0.f);
        if (dx != 0)
          for (int j = dx < 0 ? 0 : s.w - 1; j < length; j += s.w)
            columns[j] = 0.f;
      }
}

// With even input dimensions, the only padding touched by stride two is
// above and to the left. The valid part of each row has a constant step.
template <bool Scatter, int K>
void StrideTwoColumns(auto *image, float *cols, const ConvShape &s, int pitch) {
  constexpr int border = K / 2;
  int oh = s.h / 2, ow = s.w / 2;
  for (int c = 0; c < s.icg; ++c)
    for (int ky = 0; ky < K; ++ky)
      for (int kx = 0; kx < K; ++kx) {
        float *dst = cols + ((c * K + ky) * K + kx) * pitch;
        int top = ky < border, left = kx < border;
        if constexpr (!Scatter) {
          if (top) std::fill_n(dst, ow, 0.f);
        }
        for (int y = top; y < oh; y++) {
          auto *row = image + (c * s.h + 2 * y + ky - border) * s.w;
          float *out = dst + y * ow;
          if constexpr (!Scatter) {
            if (left) out[0] = 0.f;
          }
          for (int x = left; x < ow; ++x) {
            auto &v = row[2 * x + kx - border];
            if constexpr (Scatter)
              v += out[x];
            else
              out[x] = v;
          }
        }
      }
}

// One group's columns fit in a per-call scratch buffer. The scatter uses the
// identical patch indices so overlapping receptive fields accumulate into dx.
template <bool Scatter>
void Patches(float *image, float *columns, const ConvShape &s) {
  if (s.stride == 2 && s.kw == s.kh && s.kw == 2 * s.pad + 1 && s.w % 2 == 0 &&
      s.h % 2 == 0) {
    if (s.kh == 3)
      return StrideTwoColumns<Scatter, 3>(image, columns, s, s.oh * s.ow);
    if (s.kh == 1)
      return StrideTwoColumns<Scatter, 1>(image, columns, s, s.oh * s.ow);
  }
  if constexpr (!Scatter) {
    if (s.Padded3x3()) {
      PaddedColumns(image, columns, s, s.h * s.w);
      return;
    }
  }
  for (int c = 0; c < s.icg; ++c)
    for (int ky = 0; ky < s.kh; ++ky)
      for (int kx = 0; kx < s.kw; ++kx)
        for (int oy = 0; oy < s.oh; ++oy, columns += s.ow) {
          int iy = oy * s.stride + ky - s.pad;
          if (iy < 0 || iy >= s.h) {
            if constexpr (!Scatter) std::fill_n(columns, s.ow, 0.f);
            continue;
          }
          float *row = image + (c * s.h + iy) * s.w;
          int start =
              std::clamp((s.pad - kx + s.stride - 1) / s.stride, 0, s.ow);
          int end = std::clamp((s.w + s.pad - kx + s.stride - 1) / s.stride,
                               start, s.ow);
          if constexpr (!Scatter) {
            std::fill_n(columns, start, 0.f);
            std::fill(columns + end, columns + s.ow, 0.f);
          }
          if (start == end) continue;
          if (s.stride == 1) {
            float *p = row + (start + kx - s.pad);
            if constexpr (!Scatter)
              std::copy_n(p, end - start, columns + start);
            else
              for (int i = 0; i < end - start; ++i) p[i] += columns[start + i];
            continue;
          }
          for (int ox = start; ox < end; ++ox) {
            auto &pixel = row[ox * s.stride + kx - s.pad];
            if constexpr (Scatter)
              pixel += columns[ox];
            else
              columns[ox] = pixel;
          }
        }
}

float *Ptr(const T &x) { return static_cast<float *>(x->DataPtr()); }

// Each worker processes whole samples in its own patch buffer. Keep
// Eigen and Accelerate on their existing threading policies.
int BatchParts([[maybe_unused]] int n) {
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
  return std::min(n, omp_get_max_threads());
#else
  return 1;
#endif
}

float *GradientSlice(const T &out, float *extra, int part) {
  if (!out) return nullptr;
  return part == 0 ? Ptr(out) : extra + (part - 1) * out->NumElements();
}

// Each partition owns one gradient. Reduce partitions in a fixed order,
// with adjacent coefficients independent of one another.
void MergeGradients(const T &out, const float *extra, int parts) {
  if (!out || parts == 1) return;
  int64_t len = out->NumElements();
  auto *dst = Ptr(out);
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for if (parts > 1) num_threads(parts) schedule(static)
#endif
  for (int64_t pos = 0; pos < len; pos += 256)
    for (int q = 0; q < parts - 1; ++q)
      for (int64_t j = pos; j < std::min(pos + 256, len); ++j)
        dst[j] += extra[q * len + j];
}

// For a unit-stride 3x3 filter each input pixel receives up to nine
// contributions. Gather in tap order, writing the destination just once.
template <int Width>
void GatherPadded(float *dst, const float *src, int planes,
                  int pitch = Width * Width) {
  for (int i = 0; i < planes; ++i, dst += Width * Width) {
    const auto *cols = src + size_t(i) * 9 * pitch;
    for (int y = 0; y < Width; ++y) {
      const int row = y * Width;
      for (int x = 0; x < Width; ++x) {
        int p = row + x;
        float g = 0.f;
        if (y + 1 < Width) {
          if (x + 1 < Width) g += cols[p + Width + 1];
          g += cols[pitch + p + Width];
          if (x) g += cols[2 * pitch + p + Width - 1];
        }
        if (x + 1 < Width) g += cols[3 * pitch + p + 1];
        g += cols[4 * pitch + p];
        if (x) g += cols[5 * pitch + p - 1];
        if (y) {
          if (x + 1 < Width) g += cols[6 * pitch + p - Width + 1];
          g += cols[7 * pitch + p - Width];
          if (x) g += cols[8 * pitch + p - Width - 1];
        }
        dst[p] = g;
      }
    }
  }
}

// Group short image planes into wider matrix products. The channel
// dimension stays outermost so the same weights serve every sample.
void PackedStep(const ConvShape &s, int first, int last, const float *w,
                const float *x, float *y, const float *dy, float *dx,
                float *dw) {
  const int area = s.oh * s.ow, depth = s.ic * s.kh * s.kw;
  const int input_area = s.h * s.w;
  auto strided = [&]<bool Scatter>(auto *image, float *patches, int pitch) {
    if (s.kh == 3)
      StrideTwoColumns<Scatter, 3>(image, patches, s, pitch);
    else
      StrideTwoColumns<Scatter, 1>(image, patches, s, pitch);
  };
  const int capacity = std::min(last - first, 128 / area);
  auto a = std::make_unique_for_overwrite<float[]>(capacity * area * depth);
  auto b = std::make_unique_for_overwrite<float[]>(capacity * area * s.oc);
  for (int i = first; i < last; i += capacity) {
    int bs = std::min(capacity, last - i), cols = bs * area;
    auto pack = [&](const float *src, float *dest, int rows, int pos) {
      for (int k = 0; k < rows; k++)
        std::copy_n(src + k * area, area, dest + (k * bs + pos) * area);
    };
    auto unpack = [&](const float *src, float *dest, int rows, int pos) {
      for (int k = 0; k < rows; k++)
        std::copy_n(src + (k * bs + pos) * area, area, dest + k * area);
    };
    for (int j = 0; j < bs; ++j) {
      if (y || dw) {
        const auto *src = x + size_t(i + j) * s.ic * input_area;
        if (s.stride == 2)
          strided.template operator()<false>(src, a.get() + j * area, cols);
        else if (s.Direct())
          pack(src, a.get(), depth, j);
        else
          PaddedColumns(src, a.get() + j * area, s, cols);
      }
      if (dy) pack(dy + size_t(i + j) * s.oc * area, b.get(), s.oc, j);
    }
    if (y) {
      Gemm(false, false, s.oc, cols, depth, w, a.get(), 0, b.get());
      for (int j = 0; j < bs; ++j)
        unpack(b.get(), y + size_t(i + j) * s.oc * area, s.oc, j);
    }
    if (dw)
      Gemm(false, true, s.oc, depth, cols, b.get(), a.get(),
           i == first ? 0.f : 1.f, dw);
    if (dx) {
      Gemm(true, false, depth, cols, s.oc, w, b.get(), 0, a.get());
      for (int j = 0; j < bs; ++j) {
        auto *dst = dx + size_t(i + j) * s.ic * input_area;
        if (s.stride == 2) {
          std::fill_n(dst, s.ic * input_area, 0.f);
          strided.template operator()<true>(dst, a.get() + j * area, cols);
        } else if (s.Direct())
          unpack(a.get(), dst, depth, j);
        else if (s.w == 4)
          GatherPadded<4>(dst, a.get() + j * area, s.ic, cols);
        else
          GatherPadded<8>(dst, a.get() + j * area, s.ic, cols);
      }
    }
  }
}
bool UsePack(const ConvShape &s) {
  if (s.n < 2 || s.groups != 1 || s.ic < 128 || s.oc < 128 || s.h != s.w ||
      (s.oh != 4 && s.oh != 8))
    return false;
#ifdef INFINI_USE_MKL_AVX2
  if (s.stride == 2)
    return s.h == s.oh * 2 && s.kw == s.kh && (s.kw == 1 || s.kw == 3) &&
           s.pad == s.kw / 2;
#endif
  return s.Padded3x3() || s.Direct();
}
// A depthwise group has just one input and output. Reuse a single
// zero-bordered plane for direct convolution instead of nine im2col rows.
bool DirectDepthwise(const ConvShape &s) {
#if defined(__APPLE__) || defined(INFINI_USE_MKL_AVX2)
  return s.icg == 1 && s.ocg == 1 && s.kh == 3 && s.kw == 3 && s.pad == 1 &&
         (s.stride == 1 || s.stride == 2) && s.h == s.w && s.w <= 64 &&
         s.ow % 4 == 0;
#else
  return false;
#endif
}

float DepthwisePixel(const float *top, const float *mid, const float *bot,
                     const float *w) {
#if defined(INFINI_USE_MKL_AVX2)
  // oneMKL's 1x9 matrix product combines two groups of four terms
  // before the final tap. Keep the paired products in the same order.
  float a = std::fma(w[0], top[0], w[2] * top[2]);
  float b = std::fma(w[1], top[1], w[3] * mid[0]);
  float c = std::fma(w[4], mid[1], w[6] * bot[0]);
  float d = std::fma(w[5], mid[2], w[7] * bot[1]);
  return std::fma(w[8], bot[2], (a + b) + (c + d));
#else
  // Accelerate walks all nine taps in order.
  float acc = 0.f;
  for (int i = 0; i < 3; ++i) acc = std::fma(w[i], top[i], acc);
  for (int i = 0; i < 3; ++i) acc = std::fma(w[3 + i], mid[i], acc);
  for (int i = 0; i < 3; ++i) acc = std::fma(w[6 + i], bot[i], acc);
  return acc;
#endif
}

template <int Stride>
void DepthwiseForward(const ConvShape &s, int first, int last, const float *x,
                      const float *weight, float *y) {
  int pitch = s.w + 2;
  std::vector<float> padded((s.h + 2) * pitch);
  for (int i = first * s.ic; i < last * s.ic; ++i) {
    auto *src = x + size_t(i) * s.h * s.w;
    auto *dst = y + size_t(i) * s.oh * s.ow;
    auto *w = weight + (i % s.ic) * 9;
    for (int r = 0; r < s.h; ++r)
      std::copy_n(src + r * s.w, s.w, padded.data() + (r + 1) * pitch + 1);
    for (int r = 0; r < s.oh; ++r) {
      const auto *row = padded.data() + r * Stride * pitch;
      for (int c = 0; c < s.ow; ++c) {
        auto *p = row + c * Stride;
        dst[r * s.ow + c] = DepthwisePixel(p, p + pitch, p + pitch * 2, w);
      }
    }
  }
}

#if defined(INFINI_USE_MKL_AVX2) && defined(__GNUC__)

struct Neighbors {
  __m512 left, center, right;
};

// Each vector contains complete rows. The masks stop shifts across row
// boundaries. A zero predecessor or successor supplies the vertical halo.
template <int Side>
__attribute__((always_inline, target("avx512f"))) inline Neighbors RowNeighbors(
    __m512i value) {
  constexpr unsigned first = 0xffffu / ((1u << Side) - 1u);
  constexpr __mmask16 left = 0xffffu ^ first;
  constexpr __mmask16 right = 0xffffu ^ (first << (Side - 1));
  return {
      _mm512_castsi512_ps(_mm512_maskz_alignr_epi32(left, value, value, 15)),
      _mm512_castsi512_ps(value),
      _mm512_castsi512_ps(_mm512_maskz_alignr_epi32(right, value, value, 1))};
}

__attribute__((always_inline, target("avx512f"))) inline __m512 DepthwiseDots(
    const Neighbors &top, const Neighbors &mid, const Neighbors &bot,
    const float *w) {
  // Preserve the 4+4+1 reduction order in DepthwisePixel.
  auto a = _mm512_fmadd_ps(top.left, _mm512_set1_ps(w[0]),
                           _mm512_mul_ps(top.right, _mm512_set1_ps(w[2])));
  auto b = _mm512_fmadd_ps(top.center, _mm512_set1_ps(w[1]),
                           _mm512_mul_ps(mid.left, _mm512_set1_ps(w[3])));
  auto c = _mm512_fmadd_ps(mid.center, _mm512_set1_ps(w[4]),
                           _mm512_mul_ps(bot.left, _mm512_set1_ps(w[6])));
  auto d = _mm512_fmadd_ps(mid.right, _mm512_set1_ps(w[5]),
                           _mm512_mul_ps(bot.center, _mm512_set1_ps(w[7])));
  auto sum = _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d));
  return _mm512_fmadd_ps(bot.right, _mm512_set1_ps(w[8]), sum);
}

template <int Side>
__attribute__((target("avx512f"))) void DepthwiseRows(const ConvShape &s,
                                                      int first, int last,
                                                      const float *x,
                                                      const float *weight,
                                                      float *y) {
  constexpr int area = Side * Side;
  static_assert(Side == 4 || Side == 8 || Side == 16);
  for (int n = first; n < last; ++n) {
    auto *src = x + size_t(n) * s.ic * area;
    auto *dst = y + size_t(n) * s.ic * area;
    for (int c = 0; c < s.ic; ++c, src += area, dst += area) {
      const auto *w = weight + c * 9;
      __m512i prev = _mm512_setzero_si512();
      __m512i mid = _mm512_loadu_si512(src);
      for (int j = 0; j < area; j += 16) {
        auto next = j + 16 < area ? _mm512_loadu_si512(src + j + 16)
                                  : _mm512_setzero_si512();
        auto top = _mm512_alignr_epi32(mid, prev, 16 - Side);
        auto bot = Side == 16 ? next : _mm512_alignr_epi32(next, mid, Side);
        auto v = DepthwiseDots(RowNeighbors<Side>(top), RowNeighbors<Side>(mid),
                               RowNeighbors<Side>(bot), w);
        _mm512_storeu_ps(dst + j, v);
        prev = mid;
        mid = next;
      }
    }
  }
}
// Process 16 output positions against a vector of 16 output channels.
// The first and last tiles of a plane can omit one row of filter taps.
template <int Side, int Stride, int Row, int Col, int First = 0, int Last = 9>
__attribute__((always_inline, target("avx512f"))) inline void AccumulateTaps(
    const float *x, const float *w, __m512 *acc) {
#pragma GCC unroll 9
  for (int t = First; t < Last; ++t) {
    __m512 v = _mm512_loadu_ps(w + t * 16);
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
      int r = (Row + i / Side) * Stride + t / 3 - 1,
          c = (Col + i % Side) * Stride + t % 3 - 1;
      if (static_cast<unsigned>(r) < Side * Stride &&
          static_cast<unsigned>(c) < Side * Stride)
        acc[i] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[r * Side * Stride + c]),
                                 acc[i]);
    }
  }
}
// Partition the reduction to match the FP32 oneMKL products used here.
// Each group starts at zero and is added to the running sum.
template <int Side, int Stride, int Row, int Col, int Chunk>
__attribute__((always_inline, target("avx512f"))) inline void
AccumulateChannels(const float *x, const float *w, __m512 *sums) {
  // The 64-channel product has two 288-tap groups. With 128 or
  // more channels, the 384-tap boundary can split a 3x3 filter.
  constexpr int taps = Side * Stride == 32 ? 288 : 384;
  constexpr int start = Chunk * taps, end = start + taps, lo = (start + 8) / 9,
                hi = end / 9, plane = Side * Side * Stride * Stride;
  __m512 a[16] = {};
  if constexpr (start % 9)
    AccumulateTaps<Side, Stride, Row, Col, start % 9, 9>(
        x + (lo - 1) * plane, w + (lo - 1) * 9 * 16, a);
  for (int c = lo; c < hi; c++)
    AccumulateTaps<Side, Stride, Row, Col>(x + c * plane, w + c * 9 * 16, a);
  if constexpr (end % 9)
    AccumulateTaps<Side, Stride, Row, Col, 0, end % 9>(x + hi * plane,
                                                       w + hi * 9 * 16, a);
#pragma GCC unroll 16
  for (int j = 0; j < 16; j++) sums[j] = _mm512_add_ps(sums[j], a[j]);
}
template <int Side, int Stride, int Row, int Col>
__attribute__((noinline, target("avx512f"))) void ConvolvePatch(
    const float *x, const float *weight, float *y, int channels) {
  constexpr int plane = Side * Side * Stride * Stride;
  alignas(64) __m512 sum[16] = {};
  constexpr int step = Side * Stride == 32 ? 32 : 128;
  for (int ci = 0; ci < channels; ci += step) {
    const auto *src = x + ci * plane;
    const auto *f = weight + ci * 9 * 16;
    AccumulateChannels<Side, Stride, Row, Col, 0>(src, f, sum);
    if constexpr (step == 128) {
      AccumulateChannels<Side, Stride, Row, Col, 1>(src, f, sum);
      AccumulateChannels<Side, Stride, Row, Col, 2>(src, f, sum);
    }
  }
  // Transpose the four 4x4 submatrices in each group of SIMD lanes,
  // then permute 128-bit groups to store complete NCHW rows.
#pragma GCC unroll 4
  for (int i = 0; i < 16; i += 4) {
    auto a = _mm512_unpacklo_ps(sum[i], sum[i + 1]);
    auto b = _mm512_unpackhi_ps(sum[i], sum[i + 1]);
    auto c = _mm512_unpacklo_ps(sum[i + 2], sum[i + 3]);
    auto d = _mm512_unpackhi_ps(sum[i + 2], sum[i + 3]);
    sum[i] = _mm512_shuffle_ps(a, c, 0x44);
    sum[i + 1] = _mm512_shuffle_ps(a, c, 0xee);
    sum[i + 2] = _mm512_shuffle_ps(b, d, 0x44);
    sum[i + 3] = _mm512_shuffle_ps(b, d, 0xee);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; i++) {
    auto a = _mm512_shuffle_f32x4(sum[i], sum[i + 4], 0x44);
    auto b = _mm512_shuffle_f32x4(sum[i], sum[i + 4], 0xee);
    auto c = _mm512_shuffle_f32x4(sum[i + 8], sum[i + 12], 0x44);
    auto d = _mm512_shuffle_f32x4(sum[i + 8], sum[i + 12], 0xee);
    _mm512_storeu_ps(y + i * Side * Side, _mm512_shuffle_f32x4(a, c, 0x88));
    _mm512_storeu_ps(y + (i + 4) * Side * Side,
                     _mm512_shuffle_f32x4(a, c, 0xdd));
    _mm512_storeu_ps(y + (i + 8) * Side * Side,
                     _mm512_shuffle_f32x4(b, d, 0x88));
    _mm512_storeu_ps(y + (i + 12) * Side * Side,
                     _mm512_shuffle_f32x4(b, d, 0xdd));
  }
}
template <int Side, int Stride>
void ConvolveSquare(int n, int channels, int outputs, const float *w,
                    const float *x, float *y, int threads) {
  constexpr int area = Side * Side, plane = area * Stride * Stride;
  int depth = channels * 9;
  // Share each packed filter across samples. Parallelize over samples
  // as well when the number of filter tiles alone would leave cores idle.
  int groups = std::min(n, (threads + outputs / 16 - 1) / (outputs / 16));
#ifdef _OPENMP
#pragma omp parallel if (threads > 1) num_threads(threads)
#endif
  {
    auto packed = std::make_unique_for_overwrite<float[]>(16 * depth);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int job = 0; job < (outputs / 16) * groups; ++job) {
      int co = job / groups * 16, grp = job % groups;
      for (int k = 0; k < depth; k += 16)
        for (int c = 0; c < 16; c++)
          for (int j = 0; j < 16; j++)
            packed[(k + j) * 16 + c] = w[(co + c) * depth + k + j];
      const float *weight = packed.get();
      for (int i = grp * n / groups; i < (grp + 1) * n / groups; i++) {
        const auto *src = x + i * channels * plane;
        auto *dst = y + (i * outputs + co) * area;
        constexpr int rows = Side == 32 ? 1 : 16 / Side;
        auto process = [&]<int Col>() {
          ConvolvePatch<Side, Stride, 0, Col>(src, weight, dst + Col, channels);
          if constexpr (Side > 4) {
            for (int r = rows; r < Side - rows; r += rows)
              ConvolvePatch<Side, Stride, rows, Col>(
                  src + (r - rows) * Side * Stride * Stride, weight,
                  dst + r * Side + Col, channels);
            ConvolvePatch<Side, Stride, Side - rows, Col>(
                src, weight, dst + area - rows * Side + Col, channels);
          }
        };
        process.template operator()<0>();
        if constexpr (Side == 32) process.template operator()<16>();
      }
    }
  }
}
#endif

T Conv2dForward(T x, T weight, T bias, int stride, int padding, int groups) {
  ConvShape s(x, weight, stride, padding, groups);
  const int sites = s.oh * s.ow, depth = s.icg * s.kh * s.kw;
  auto y = std::make_shared<Tensor>(Shape{s.n, s.oc, s.oh, s.ow},
                                    DataType::kFLOAT32);
#if defined(INFINI_USE_MKL_AVX2) && defined(__GNUC__)
  // The CIFAR residual stages double the channels as the side halves.
  // Restrict the fixed tiles to those shapes and 32-bit element offsets.
  constexpr int row_features = 2048;
  if (!bias && groups == 1 && s.n >= 8 && x->NumElements() <= INT32_MAX &&
      y->NumElements() <= INT32_MAX && s.kh == 3 && s.kw == 3 && s.pad == 1 &&
      (stride == 1 || stride == 2) &&
      (s.oh == 4 || s.oh == 8 || s.oh == 16 || (s.oh == 32 && stride == 1)) &&
      s.h == s.w && s.h == s.oh * stride && s.ic == row_features / s.h &&
      s.oc == row_features / s.oh && __builtin_cpu_supports("avx512f")) {
    auto fn = ConvolveSquare<32, 1>;
    if (s.oh == 4)
      fn = stride == 1 ? ConvolveSquare<4, 1> : ConvolveSquare<4, 2>;
    else if (s.oh == 8)
      fn = stride == 1 ? ConvolveSquare<8, 1> : ConvolveSquare<8, 2>;
    else if (s.oh == 16)
      fn = stride == 1 ? ConvolveSquare<16, 1> : ConvolveSquare<16, 2>;
    fn(s.n, s.ic, s.oc, Ptr(weight), Ptr(x), Ptr(y),
       BatchParts(s.oc / 16 * s.n));
    return y;
  }
#endif
  const int parts = BatchParts(s.n);
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for if (parts > 1) num_threads(parts) schedule(static)
#endif
  for (int part = 0; part < parts; ++part) {
    const int first = int64_t(s.n) * part / parts,
              last = int64_t(s.n) * (part + 1) / parts;
#ifdef INFINI_USE_MKL_AVX2
    // Stream eight rows per product on the largest CIFAR feature maps.
    // A complete 3x3 patch matrix here would exceed the per-core L2.
    if (!bias && groups == 1 && s.Padded3x3() && s.h == 32 && s.w == 32 &&
        s.ic >= 64) {
      constexpr int band = 8 * 32;
      auto cols = std::make_unique_for_overwrite<float[]>(depth * band);
      for (int b = first; b < last; ++b)
        for (int start = 0; start < sites; start += band) {
          PaddedColumns(Ptr(x) + b * s.ic * sites, cols.get(), s, band, start,
                        band);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s.oc, band,
                      depth, 1.f, Ptr(weight), depth, cols.get(), band, 0.f,
                      Ptr(y) + b * s.oc * sites + start, sites);
        }
      continue;
    }
#endif
    if (!bias && DirectDepthwise(s)) {
#if defined(INFINI_USE_MKL_AVX2) && defined(__GNUC__)
      if (s.stride == 1 && (s.w == 4 || s.w == 8 || s.w == 16) &&
          __builtin_cpu_supports("avx512f")) {
        auto rows = s.w == 4   ? DepthwiseRows<4>
                    : s.w == 8 ? DepthwiseRows<8>
                               : DepthwiseRows<16>;
        rows(s, first, last, Ptr(x), Ptr(weight), Ptr(y));
        continue;
      }
#endif
      auto run = s.stride == 1 ? DepthwiseForward<1> : DepthwiseForward<2>;
      run(s, first, last, Ptr(x), Ptr(weight), Ptr(y));
      continue;
    }
    if (!bias && UsePack(s)) {
      PackedStep(s, first, last, Ptr(weight), Ptr(x), Ptr(y), nullptr, nullptr,
                 nullptr);
      continue;
    }
    std::vector<float> scratch(s.Direct() ? 0 : depth * sites);
    for (int b = first; b < last; ++b)
      for (int g = 0; g < groups; ++g) {
        float *input = Ptr(x) + (b * groups + g) * s.icg * s.h * s.w;
        float *cols = input;
        if (!s.Direct()) {
          cols = scratch.data();
          Patches<false>(input, cols, s);
        }
        float *output = Ptr(y) + (b * groups + g) * s.ocg * sites;
        Gemm(false, false, s.ocg, sites, depth, Ptr(weight) + g * s.ocg * depth,
             cols, 0, output);
        if (bias)
          for (int c = 0; c < s.ocg; ++c) {
            const float v = Ptr(bias)[g * s.ocg + c];
            for (int j = 0; j < sites; ++j) output[c * sites + j] += v;
          }
      }
  }
  return y;
}

bool GatherImage(float *dst, const float *cols, const ConvShape &s) {
  if (!s.Padded3x3() || s.h != s.w) return false;
  switch (s.w) {
    case 4:
      GatherPadded<4>(dst, cols, s.icg);
      break;
    case 8:
      GatherPadded<8>(dst, cols, s.icg);
      break;
    case 16:
      GatherPadded<16>(dst, cols, s.icg);
      break;
    case 32:
      GatherPadded<32>(dst, cols, s.icg);
      break;
    case 64:
      GatherPadded<64>(dst, cols, s.icg);
      break;
    default:
      return false;
  }
  return true;
}

// For a one-channel group the input gradient is a scaled sum of nine
// output planes. Keep the scatter order of the column implementation.
void DepthwiseInputGrad(const float *dy, const float *w, float *dx,
                        const ConvShape &s) {
  for (int ky = 0; ky < 3; ++ky) {
    for (int kx = 0; kx < 3; ++kx) {
      float tap = w[ky * 3 + kx];
      int left = kx == 0, right = s.w - (kx == 2);
      for (int y = (ky == 0); y < s.h - (ky == 2); ++y) {
        auto *row = dx + (y + ky - 1) * s.w + (left + kx - 1);
        auto *grad = dy + y * s.w + left;
        for (int i = 0; i < right - left; ++i) row[i] += grad[i] * tap;
      }
    }
  }
}

// Gather dX from a zero-bordered dY plane. Stride two inserts zeros
// between gradient pixels. Accumulate dW by column to reuse the same nine
// values and keep the inner loop independent across adjacent pixels.
template <int Width>
#if defined(INFINI_USE_MKL_AVX2) && defined(__GNUC__) && \
    !defined(__clang__) && defined(__linux__)
// More vector registers let the compiler keep the nine column sums live.
// Let the runtime select the baseline implementation on AVX2-only hosts.
__attribute__((target_clones("avx512f", "default")))
#endif
void GatherDepthwise(const ConvShape &s, int first, int last, const float *x,
                     const float *w, const float *dy, float *dx, float *dw) {
  constexpr int Pitch = Width + 2, Area = Width * Width;
  float halo[Pitch * Pitch] = {};
  std::fill_n(dw, s.ic * 9, 0.f);
  for (int b = first; b < last; ++b)
    for (int c = 0; c < s.ic; ++c) {
      const size_t index = size_t(b) * s.ic + c;
      const size_t plane = index * Area;
      auto *src = dy + index * s.oh * s.ow;
      if (s.stride == 1) {
        for (int r = 0; r < Width; ++r)
          std::copy_n(src + r * Width, Width, halo + (r + 1) * Pitch + 1);
      } else {
        for (int r = 0; r < s.oh; ++r)
          for (int col = 0; col < s.ow; ++col)
            halo[(2 * r + 1) * Pitch + 2 * col + 1] = src[r * s.ow + col];
      }
      float sum[9][Width] = {};
      for (int r = 0; r < Width; ++r) {
#if defined(_OPENMP)
#pragma omp simd
#endif
        for (int col = 0; col < Width; ++col) {
          size_t p = plane + r * Width + col;
          float val = 0.f;
          for (int k = 0; k < 9; ++k) {
            float g = halo[(r + 2 - k / 3) * Pitch + col + 2 - k % 3];
            sum[k][col] += x[p] * g;
            val += w[c * 9 + k] * g;
          }
          dx[p] = val;
        }
      }
      for (int k = 0; k < 9; ++k) {
        float val = 0;
        for (float item : sum[k]) val += item;
        dw[c * 9 + k] += val;
      }
    }
}

#if defined(INFINI_USE_MKL_AVX2)
// Apply a short map along both axes. The intermediate is transposed so
// both passes read contiguous vectors.
template <int In, int Out, class Map, class Value>
inline void TransformTile(const Value *src, Value *dst, Map map) {
  Value tmp[Out][In];
  for (int i = 0; i < In; ++i) {
    Value row[Out];
    map(src + i * In, row);
    for (int j = 0; j < Out; ++j) tmp[j][i] = row[j];
  }
  for (int j = 0; j < Out; ++j) {
    Value col[Out];
    map(tmp[j], col);
    for (int i = 0; i < Out; ++i) dst[i * Out + j] = col[i];
  }
}

// F(2,3) uses four tiles per vector. A 4x4 plane gives us two
// tiles per row, so the upper two lanes come from the next tile row.
template <int Side>
struct SmallTiles {
  using V = __m128;
  static constexpr int lanes = 4, rows = Side == 4 ? 4 : 2, tile = 2;
  static constexpr float scale = 1.f;
  static V Load(const float *p) { return _mm_loadu_ps(p); }
  static void Store(float *p, V a) { _mm_storeu_ps(p, a); }
  static void Split(const float *p, int pitch, V *v) {
    V a = Load(p), b = Load(p + (Side == 4 ? 2 * pitch : 4));
    v[0] = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
    v[1] = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
  }
  static void Read(const float *p, int pitch, V *v) {
    Split(p, pitch, v);
    Split(p + 2, pitch, v + 2);
  }
  static void Write(float *p, V *v) {
    constexpr int offset = Side == 4 ? 2 * Side : 4;
    Store(p, _mm_unpacklo_ps(v[0], v[1]));
    Store(p + offset, _mm_unpackhi_ps(v[0], v[1]));
  }
  static void Filter(const float *a, float *b) {
    b[0] = a[2];
    b[1] = .5f * (a[2] + a[1] + a[0]);
    b[2] = .5f * (a[2] - a[1] + a[0]);
    b[3] = a[0];
  }
  static void Project(const float *a, float *b) {
    float even = .5f * (a[1] + a[2]);
    b[2] = a[0] + even;
    b[1] = .5f * (a[1] - a[2]);
    b[0] = a[3] + even;
  }
  static void Patch(const V *a, V *b) {
    b[0] = a[0] - a[2];
    b[1] = a[1] + a[2];
    b[2] = a[2] - a[1];
    b[3] = a[1] - a[3];
  }
  static void Inverse(const V *a, V *b) {
    b[0] = (a[0] + a[1]) + a[2];
    b[1] = (a[1] - a[2]) - a[3];
  }
  static void Gradient(const V *a, V *b) {
    b[0] = a[0];
    b[1] = a[0] + a[1];
    b[2] = a[0] - a[1];
    b[3] = -a[1];
  }
};

// F(4,3) uses four or eight tiles per row. Scale each filter axis
// by three to make its coefficients binary fractions. Undo both factors
// after projecting the gradients back to the original coordinates.
template <int Side>
struct LargeTiles {
  static constexpr int lanes = Side / 4, rows = 4, tile = 4;
  static constexpr float scale = 1.f / 9.f;
  static auto Load(const float *p) {
    if constexpr (Side == 32)
      return _mm256_loadu_ps(p);
    else
      return _mm_loadu_ps(p);
  }
  using V = decltype(Load(nullptr));
  static void Store(float *p, V a) {
    if constexpr (Side == 32)
      _mm256_storeu_ps(p, a);
    else
      _mm_storeu_ps(p, a);
  }
  static void Transpose(V *v) {
    if constexpr (Side == 32) {
      V a = _mm256_unpacklo_ps(v[0], v[1]), b = _mm256_unpackhi_ps(v[0], v[1]);
      V c = _mm256_unpacklo_ps(v[2], v[3]), d = _mm256_unpackhi_ps(v[2], v[3]);
      v[0] = _mm256_shuffle_ps(a, c, 0x44);
      v[1] = _mm256_shuffle_ps(a, c, 0xee);
      v[2] = _mm256_shuffle_ps(b, d, 0x44);
      v[3] = _mm256_shuffle_ps(b, d, 0xee);
    } else
      _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
  }
  static void Split(const float *p, int, V *v) {
    for (int i = 0; i < 4; i++) {
      if constexpr (Side == 32)
        v[i] = _mm256_set_m128(_mm_loadu_ps(p + 16 + 4 * i),
                               _mm_loadu_ps(p + 4 * i));
      else
        v[i] = _mm_loadu_ps(p + 4 * i);
    }
    Transpose(v);
  }
  static void Read(const float *p, int pitch, V *v) {
    Split(p, pitch, v);
    Split(p + 2, pitch, v + 2);
  }
  static void Write(float *p, V *v) {
    Transpose(v);
    for (int j = 0; j < 4; ++j) {
      V out = v[j] * scale;
      if constexpr (Side == 32) {
        _mm_storeu_ps(p + 4 * j, _mm256_castps256_ps128(out));
        _mm_storeu_ps(p + 4 * j + 16, _mm256_extractf128_ps(out, 1));
      } else
        Store(p + 4 * j, out);
    }
  }
  static void Filter(const float *a, float *b) {
    float u = a[2] + a[0], v = a[2] + 4.f * a[0];
    b[0] = a[2] * .75f;
    b[1] = (u + a[1]) * (-.5f);
    b[2] = (u - a[1]) * (-.5f);
    b[3] = (v + 2.f * a[1]) * .125f;
    b[4] = (v - 2.f * a[1]) * .125f;
    b[5] = 3.f * a[0];
  }
  static void Project(const float *a, float *b) {
    float ab = (a[1] + a[2]) * .5f, cd = (a[3] + a[4]) * .125f;
    b[2] = a[0] * .75f - ab + cd;
    b[1] = (a[2] - a[1]) * .5f + (a[3] - a[4]) * .25f;
    b[0] = a[5] * 3.f - ab + 4.f * cd;
  }
  static void Patch(const V *x, V *y) {
    V a = x[4] - 4.f * x[2], b = x[3] - 4.f * x[1], c = x[4] - x[2],
      d = 2.f * (x[3] - x[1]);
    y[0] = 4.f * x[0] - 5.f * x[2] + x[4];
    y[1] = a + b;
    y[2] = a - b;
    y[3] = c + d;
    y[4] = c - d;
    y[5] = 4.f * x[1] - 5.f * x[3] + x[5];
  }
  static void Inverse(const V *a, V *b) {
    V u = a[1] + a[2], v = a[3] + a[4], c = a[1] - a[2], d = a[3] - a[4];
    b[0] = (a[0] + u) + v;
    b[1] = c + 2.f * d;
    b[2] = u + 4.f * v;
    b[3] = (c + 8.f * d) + a[5];
  }
  static void Gradient(const V *x, V *y) {
    V a = x[0] + x[2], b = x[1] + x[3], c = x[0] + 4.f * x[2],
      d = 2.f * x[1] + 8.f * x[3];
    y[0] = x[0];
    y[1] = a + b;
    y[2] = a - b;
    y[3] = c + d;
    y[4] = c - d;
    y[5] = x[3];
  }
};

// With unit stride and one-pixel padding, dX is a convolution of dY
// with rotated filters. Exchanging operands in dW lets it reuse the
// same B^T dY B. Filter and Project each reverse the three taps on
// both axes, so the inverse can write disjoint dX tiles directly.
template <int Side>
void WinogradGradients(const ConvShape &s, const float *x, const float *w,
                       const float *dy, float *dx, float *dw) {
  using Group =
      std::conditional_t<(Side <= 8), SmallTiles<Side>, LargeTiles<Side>>;
  using V = typename Group::V;
  constexpr int tile = Group::tile, D = tile + 2, Q = D * D, area = Side * Side;
  constexpr int per_image = area / (tile * tile), Pitch = Side + 2;
  // Bound each activation buffer to 8 MiB plus padding. Separate transform
  // planes by an extra cache line to reduce L1 set conflicts.
  constexpr int budget = Side <= 8 ? (1 << 17) : (1 << 15);
  const int c = s.ic, pairs = c * c;
  const int block = std::min(s.n, std::max(1, budget / (per_image * c)));
  constexpr int pad = 16;
  const int pitch = pairs + pad;
  auto data = std::make_unique_for_overwrite<float[]>(
      Q * (per_image * block * c + pad));
  auto delta = std::make_unique_for_overwrite<float[]>(
      Q * (per_image * block * c + pad));
  auto filters = std::make_unique_for_overwrite<float[]>(Q * pitch);
  auto taps = std::make_unique_for_overwrite<float[]>(Q * pitch);
#ifdef _OPENMP
  const int workers = std::min(Q, BatchParts(c));
#pragma omp parallel if (workers > 1) num_threads(workers)
#endif
  {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int i = 0; i < pairs; ++i) {
      float v[Q];
      TransformTile<3, D>(w + i * 9, v, Group::Filter);
      for (int j = 0; j < Q; ++j) filters[j * pitch + i] = v[j];
    }
    // Keep the border clear between images. The interior is overwritten.
    float input[Pitch * Pitch] = {};
    for (int start = 0; start < s.n; start += block) {
      const int count = std::min(s.n - start, block);
      const int tiles = per_image * count, stride = tiles * c + pad;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int ch = 0; ch < c; ++ch)
        for (int n = 0; n < count; ++n) {
          int plane = ((start + n) * c + ch) * area;
          int pos = ch * tiles + n * per_image;
          for (int r = 0; r < Side; r++)
            std::copy_n(dy + plane + r * Side, Side,
                        input + (r + 1) * Pitch + 1);
          for (int y = 0; y < Side; y += Group::rows, pos += Group::lanes) {
            V a[Q], b[Q], g[tile * tile];
            for (int r = 0; r < D; r++)
              Group::Read(input + (y + r) * Pitch, Pitch, a + r * D);
            TransformTile<D, D>(a, b, Group::Patch);
            for (int j = 0; j < Q; j++)
              Group::Store(&data[j * stride + pos], b[j]);
            for (int r = 0; r < tile; r++)
              Group::Split(x + plane + (y + r) * Side, Side, g + tile * r);
            TransformTile<tile, D>(g, b, Group::Gradient);
            for (int j = 0; j < Q; j++)
              Group::Store(&delta[j * stride + pos], b[j]);
          }
        }
        // V = B^T dY B and G = A X A^T. Accumulate V G^T for dW
        // before reusing G for the product that yields dX.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int p = 0; p < Q; ++p) {
        float *v = data.get() + p * stride, *g = delta.get() + p * stride;
        Gemm(false, true, c, c, tiles, v, g, start ? 1.f : 0.f,
             taps.get() + pitch * p);
        Gemm(true, false, c, tiles, c, filters.get() + pitch * p, v, 0, g);
      }
      // Each tile owns its output pixels. No overlap accumulation is needed.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int ch = 0; ch < c; ++ch)
        for (int n = 0; n < count; ++n) {
          float *dest = dx + ((start + n) * c + ch) * area;
          int pos = ch * tiles + n * per_image;
          for (int y = 0; y < Side; y += Group::rows, pos += Group::lanes) {
            V a[Q], b[tile * tile];
            for (int j = 0; j < Q; j++)
              a[j] = Group::Load(&delta[j * stride + pos]);
            TransformTile<D, tile>(a, b, Group::Inverse);
            for (int r = 0; r < tile; ++r)
              Group::Write(dest + (y + r) * Side, b + r * tile);
          }
        }
    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int i = 0; i < pairs; ++i) {
      float a[Q];
      for (int j = 0; j < Q; ++j) a[j] = taps[j * pitch + i];
      TransformTile<D, 3>(a, dw + 9 * i, Group::Project);
      for (int j = 0; j < 9; j++) dw[9 * i + j] *= Group::scale;
    }
  }
}
#endif

Ts Conv2dBackward(T x, T weight, T dy, int stride, int padding, int groups,
                  bool need_x, bool need_w, bool need_b) {
  ConvShape s(x, weight, stride, padding, groups);
  const int sites = s.oh * s.ow, depth = s.icg * s.kh * s.kw;
  auto dx = need_x ? std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32)
                   : nullptr;
  auto dw = need_w
                ? std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32)
                : nullptr;
  auto db = need_b ? std::make_shared<Tensor>(Shape{s.oc}, DataType::kFLOAT32)
                   : nullptr;
#if defined(INFINI_USE_MKL_AVX2)
  if (dx && dw && !db && groups == 1 && s.ic == s.oc && s.Padded3x3() &&
      s.ic >= 64 && s.ic <= 512 && s.n >= 8 && s.n <= 256 && s.h == s.w) {
    decltype(&WinogradGradients<4>) run = nullptr;
    switch (s.h) {
      case 4:
        run = WinogradGradients<4>;
        break;
      case 8:
        run = WinogradGradients<8>;
        break;
      case 16:
        run = WinogradGradients<16>;
        break;
      case 32:
        run = WinogradGradients<32>;
        break;
    }
    if (run) {
      run(s, Ptr(x), Ptr(weight), Ptr(dy), Ptr(dx), Ptr(dw));
      return {dx, dw, db};
    }
  }
#endif
  if (db) db->Fill(0.f);
  const int parts = BatchParts(s.n);
  // GEMM uses beta=0 on the first image of each partition. It will
  // initialize every weight entry, even when the scratch space is reused.
  auto extra_w = dw && parts > 1 ? std::make_unique_for_overwrite<float[]>(
                                       (parts - 1) * dw->NumElements())
                                 : nullptr;
  std::vector<float> extra_b(db ? (parts - 1) * db->NumElements() : 0);
#if defined(_OPENMP) && defined(INFINI_USE_MKL_AVX2)
#pragma omp parallel for if (parts > 1) num_threads(parts) schedule(static)
#endif
  for (int part = 0; part < parts; ++part) {
    float *weight_grad = GradientSlice(dw, extra_w.get(), part);
    float *bias_grad = GradientSlice(db, extra_b.data(), part);
    const int first = int64_t(s.n) * part / parts,
              last = int64_t(s.n) * (part + 1) / parts;
    // When every worker owns just one image there is no reuse across
    // samples. Keep the BLAS reduction order for those short partitions.
    if (dx && dw && !db && DirectDepthwise(s) && (parts == 1 || s.n > parts)) {
      decltype(&GatherDepthwise<4>) run = nullptr;
      switch (s.w) {
        case 4:
          run = GatherDepthwise<4>;
          break;
        case 8:
          run = GatherDepthwise<8>;
          break;
        case 16:
          run = GatherDepthwise<16>;
          break;
        case 32:
          run = GatherDepthwise<32>;
          break;
        case 64:
          run = GatherDepthwise<64>;
          break;
      }
      if (run) {
        run(s, first, last, Ptr(x), Ptr(weight), Ptr(dy), Ptr(dx), weight_grad);
        continue;
      }
    }
    if (!db && UsePack(s)) {
      PackedStep(s, first, last, Ptr(weight), Ptr(x), nullptr, Ptr(dy),
                 dx ? Ptr(dx) : nullptr, weight_grad);
      continue;
    }
    std::vector<float> scratch(s.Direct() ? 0 : depth * sites);
    for (int b = first; b < last; ++b)
      for (int g = 0; g < groups; ++g) {
        const int input_offset = (b * groups + g) * s.icg * s.h * s.w;
        float *output_grad = Ptr(dy) + (b * groups + g) * s.ocg * sites;
        if (dw) {
          float *input = Ptr(x) + input_offset;
          float *cols = input;
          if (!s.Direct()) {
            cols = scratch.data();
            Patches<false>(input, cols, s);
          }
          Gemm(false, true, s.ocg, depth, sites, output_grad, cols,
               b == first ? 0.f : 1.f, weight_grad + g * s.ocg * depth);
        }
        if (dx) {
          float *input_grad = Ptr(dx) + input_offset;
          if (s.icg == 1 && s.ocg == 1 && s.Padded3x3()) {
            std::fill_n(input_grad, s.h * s.w, 0.f);
            DepthwiseInputGrad(output_grad, Ptr(weight) + g * depth, input_grad,
                               s);
          } else {
            float *cols = s.Direct() ? input_grad : scratch.data();
            Gemm(true, false, depth, sites, s.ocg,
                 Ptr(weight) + g * s.ocg * depth, output_grad, 0, cols);
            if (!s.Direct() && !GatherImage(input_grad, cols, s)) {
              std::fill_n(input_grad, s.icg * s.h * s.w, 0.f);
              Patches<true>(input_grad, cols, s);
            }
          }
        }
        if (db)
          for (int c = 0; c < s.ocg; ++c) {
            double sum = 0;
            for (int j = 0; j < sites; ++j) sum += output_grad[c * sites + j];
            bias_grad[g * s.ocg + c] += sum;
          }
      }
  }
  MergeGradients(dw, extra_w.get(), parts);
  MergeGradients(db, extra_b.data(), parts);
  return {dx, dw, db};
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dForward, Conv2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dBackward, Conv2dBackward)
}  // namespace infini_train::kernels::cpu
