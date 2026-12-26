#pragma once

// 3x3 depthwise convolution and gradients in NHWC and NCHW layouts.

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "infini_train/src/kernels/cuda/vision/batch_norm.cuh"
#include "infini_train/src/kernels/cuda/vision/common.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <int Width, int Rows>
__device__ __forceinline__ void StoreNhwcGrad(const float2 (&sums)[9],
                                              float *partial, int C,
                                              float2 (&sm)[Rows][Width * 9]) {
  const int tx = threadIdx.x, ty = threadIdx.y, sp = blockIdx.y;
  const float2 zero = {0.f, 0.f};
  // Transpose the nine independent tap sums for a coalesced single store.
#pragma unroll
  for (int k = 0; k < 9; ++k) sm[ty][tx * 9 + k] = sums[k];
  __syncthreads();
  const int first = blockIdx.x * Width * 2;
#pragma unroll
  for (int i = ty * Width + tx; i < Width * 9; i += Width * Rows) {
    if (first + 2 * (i / 9) >= C) continue;
    float2 total = zero;
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      float2 v = sm[j][i];
      total.x += v.x;
      total.y += v.y;
    }
    int base = (sp * C + first) * 9 + i + (i / 9) * 9;
    partial[base] = total.x;
    partial[base + 9] = total.y;
  }
}

template <int Width, int Rows>
__device__ __forceinline__ void StoreNhwcGrad(const float2 (&sums)[9],
                                              float *partial, int C) {
  __shared__ float2 sm[Rows][Width * 9];
  StoreNhwcGrad<Width, Rows>(sums, partial, C, sm);
}

// Each thread covers a pair of channels. For dX with stride 2 one dY
// location supplies a complete 2x2 tile. Reuse the same upstream values
// for all nine dW accumulators when both gradients are requested.
template <typename T16, int S, bool Backward, bool WithGrad,
          typename Index = int, bool Normalize = false, bool Staged = false,
          bool Moments = false, int Unroll = 2>
__device__ __forceinline__ void DepthwiseNhwcColumn(
    const T16 *__restrict__ src, const T16 *__restrict__ w,
    const T16 *__restrict__ bias, T16 *__restrict__ dst, Index col, int pair,
    int pairs, int H, int W, int Oh, int Ow, const T16 *__restrict__ x,
    float2 (&sums)[9], const float *affine, const uint4 *cache = nullptr,
    const float *mean = nullptr, float4 *bn = nullptr) {
  using V = Vec2Type<T16>;
  using Pair = typename V::type;
  float2 scale = {}, bias_eff = {};
  if constexpr (Normalize) {
    scale = reinterpret_cast<const float2 *>(affine)[pair];
    bias_eff = reinterpret_cast<const float2 *>(affine)[pair + pairs];
  }
  // Staging the output BN gradient also lets us collect the input
  // BN's two gradient sums while the unnormalized pixel is in registers.
  float2 mu = {};
  if constexpr (Staged) mu = reinterpret_cast<const float2 *>(mean)[pair];
  auto activate = [&](Pair value) {
    float2 z = V::ToFloat2(value);
    if constexpr (Normalize) {
      z.x = fminf(fmaxf(fmaf(z.x, scale.x, bias_eff.x), 0.f), 6.f);
      z.y = fminf(fmaxf(fmaf(z.y, scale.y, bias_eff.y), 0.f), 6.f);
      // Restore the low-precision boundary between ReLU6 and convolution.
      z = V::ToFloat2(V::FromFloat2(z));
    }
    return z;
  };
  auto store = [&](float2 g, float2 act) {
    if constexpr (Normalize && Backward) {
      if (!(act.x > 0.f && act.x < 6.f)) g.x = 0;
      if (!(act.y > 0.f && act.y < 6.f)) g.y = 0;
    }
    return V::FromFloat2(g);
  };
  auto update = [&](int k, float2 a, float2 g) {
    sums[k].x = fmaf(a.x, g.x, sums[k].x);
    sums[k].y = fmaf(a.y, g.y, sums[k].y);
  };
  int n = col / Ow, ox = col % Ow;
  const float2 zero = {0.f, 0.f};
  const Pair *input = reinterpret_cast<const Pair *>(src) + pair;
  Pair *output = reinterpret_cast<Pair *>(dst) + pair;
  float taps[18];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float2 q =
        V::ToFloat2(reinterpret_cast<const Pair *>(w)[Index(pair) * 9 + k]);
    taps[2 * k] = q.x;
    taps[2 * k + 1] = q.y;
  }
  auto add = [&](float2 v, int i, float2 y) {
    return make_float2(fmaf(v.x, taps[i], y.x), fmaf(v.y, taps[9 + i], y.y));
  };

  if constexpr (Backward && S == 2) {
    // For even input coordinates only the central filter tap contributes.
    auto load = [&](int y, int x) {
      if (y >= Oh || x >= Ow) return zero;
      if constexpr (Staged)
        return V::ToFloat2(reinterpret_cast<const Pair *>(
            cache)[(y * 10 + threadIdx.y + 1 + x - ox) * 16 + threadIdx.x]);
      return V::ToFloat2(input[((Index(n) * Oh + y) * Ow + x) * pairs]);
    };
    float2 upper = load(0, ox), right = load(0, ox + 1);
#pragma unroll Unroll
    for (int oy = 0; oy < Oh; ++oy) {
      float2 lower = load(oy + 1, ox), corner = load(oy + 1, ox + 1);
      Pair *row = output + ((Index(n) * H + 2 * oy) * W + 2 * ox) * pairs;
      float2 a{}, b{}, c{}, d{};
      Pair x0{}, x1{}, x2{}, x3{};
      if constexpr (WithGrad) {
        const Pair *px = reinterpret_cast<const Pair *>(x) +
                         ((Index(n) * H + 2 * oy) * W + 2 * ox) * pairs + pair;
        x0 = px[0];
        x1 = px[pairs];
        x2 = px[W * pairs];
        x3 = px[(W + 1) * pairs];
        a = activate(x0);
        b = activate(x1);
        c = activate(x2);
        d = activate(x3);
        update(0, d, corner);
        update(1, c, lower);
        update(2, d, lower);
        update(3, b, right);
        update(4, a, upper);
        update(5, b, upper);
        update(6, d, right);
        update(7, c, upper);
        update(8, d, upper);
      }
      auto save = [&](Index offset, float2 g, float2 act, Pair orig, int col) {
        Pair out = store(g, act);
        row[offset] = out;
        if constexpr (Staged) {
          float2 h = V::ToFloat2(out), value = V::ToFloat2(orig);
          AddCentered(bn[col], value, mu, h);
        }
      };
      save(0, add(upper, 4, zero), a, x0, 0);
      if (2 * ox + 1 < W)
        save(pairs, add(upper, 5, add(right, 3, zero)), b, x1, 1);
      if (2 * oy + 1 < H) {
        save(Index(W) * pairs, add(upper, 7, add(lower, 1, zero)), c, x2, 0);
        if (2 * ox + 1 < W)
          save(
              (Index(W) + 1) * pairs,
              add(upper, 8, add(right, 6, add(lower, 2, add(corner, 0, zero)))),
              d, x3, 1);
      }
      upper = lower;
      right = corner;
    }
  } else {
    float2 initial =
        (!Backward && bias)
            ? V::ToFloat2(reinterpret_cast<const Pair *>(bias)[pair])
            : zero;
    auto load_row = [&](int y, float2 *r) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        int col = ox * S + k - 1;
        if (static_cast<unsigned>(y) < static_cast<unsigned>(H) &&
            ((Staged && W > 8) ||
             static_cast<unsigned>(col) < static_cast<unsigned>(W))) {
          auto value =
              Staged ? reinterpret_cast<const Pair *>(
                           cache)[(y * 10 + threadIdx.y + k) * 16 + threadIdx.x]
                     : input[((Index(n) * H + y) * W + col) * pairs];
          if constexpr (Backward)
            r[k] = V::ToFloat2(value);
          else
            r[k] = activate(value);
        } else
          r[k] = zero;
      }
    };
    float2 v[9] = {};
    load_row(0, v + 3);
#pragma unroll Unroll
    for (int oy = 0; oy < Oh; ++oy) {
      if constexpr (S == 2) {
        if (oy > 0) load_row(2 * oy, v + 3);
      }
      load_row(oy * S + 1, v + 6);
      float2 a = initial;
      float2 pixel{}, unscaled{};
      if constexpr (WithGrad) {
        Pair orig = reinterpret_cast<const Pair *>(
            x)[((Index(n) * H + oy) * W + ox) * pairs + pair];
        pixel = activate(orig);
        if constexpr (Staged) unscaled = V::ToFloat2(orig);
      }
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        float2 g = v[Backward ? 8 - k : k];
        a = add(g, k, a);
        if constexpr (WithGrad) update(k, pixel, g);
      }
      Pair saved = store(a, pixel);
      output[((Index(n) * Oh + oy) * Ow + ox) * pairs] = saved;
      if constexpr (Moments) {
        // BN sees exactly the rounded values written to the activation.
        AddMoments(*bn, V::ToFloat2(saved));
      } else if constexpr (Staged) {
        float2 h = V::ToFloat2(saved);
        AddCentered(*bn, unscaled, mu, h);
      }
#pragma unroll
      for (int k = 0; k < 9 - 3 * S; ++k) v[k] = v[k + 3 * S];
    }
  }
}

template <typename T16, int S, int Side>
__global__ void DepthwiseNhwcMoments(const T16 *src, const T16 *w, T16 *dst,
                                     const float *affine, float2 *parts,
                                     int C) {
  int pair = blockIdx.x * 16 + threadIdx.x, col = blockIdx.y * 8 + threadIdx.y;
  float2 unused[9];
  float4 a = {};
  if (pair < C / 2)
    DepthwiseNhwcColumn<T16, S, false, false, int, true, false, true, 4>(
        src, w, nullptr, dst, col, pair, C / 2, Side, Side, Side / S, Side / S,
        nullptr, unused, affine, nullptr, nullptr, &a);
  StoreColumnSums(a, parts, pair, C);
}

template <typename T16, int S, bool Backward, typename Index,
          bool Normalize = false>
__global__ void DepthwiseNhwcColumns(const T16 *__restrict__ src,
                                     const T16 *__restrict__ w,
                                     const T16 *__restrict__ bias,
                                     T16 *__restrict__ dst, int N, int pairs,
                                     int H, int W, int Oh, int Ow,
                                     const float *affine = nullptr) {
  Index idx = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= Index(N) * Ow * pairs) return;
  float2 unused[9];
  DepthwiseNhwcColumn<T16, S, Backward, false, Index, Normalize>(
      src, w, bias, dst, idx / pairs, idx % pairs, pairs, H, W, Oh, Ow, nullptr,
      unused, affine);
}

template <typename T16, int S, int Width, int Rows, bool Normalize = false>
__global__ void DepthwiseNhwcGradients(const T16 *__restrict__ x,
                                       const T16 *__restrict__ w,
                                       const T16 *__restrict__ dy,
                                       T16 *__restrict__ dx,
                                       float *__restrict__ partial, int N,
                                       int C, int H, int W, int Oh, int Ow,
                                       const float *affine = nullptr) {
  int col = blockIdx.y * Rows + threadIdx.y;
  int pair = blockIdx.x * Width + threadIdx.x;
  float2 sums[9] = {};
  if (pair < C / 2 && col < N * Ow)
    DepthwiseNhwcColumn<T16, S, true, true, int, Normalize>(
        dy, w, nullptr, dx, col, pair, C / 2, H, W, Oh, Ow, x, sums, affine);
  StoreNhwcGrad<Width, Rows>(sums, partial, C);
}

// Apply the output normalization gradient while loading a strip of
// eight columns plus its halo. Share the strip across the two input
// gradients, then reuse the same space for the filter reduction.
template <typename T16, int Side, int S>
__global__ void DepthwiseNhwcBnGrad(
    const T16 *__restrict__ x, const T16 *__restrict__ w,
    const T16 *__restrict__ post, const uint8_t *__restrict__ mask,
    const T16 *__restrict__ dy, T16 *__restrict__ dx,
    float *__restrict__ partial, int C, const float *__restrict__ affine,
    const float *__restrict__ coeff, const float *__restrict__ mean,
    float2 *stats) {
  union Memory {
    uint4 data[Side * 10 * 4];
    float2 store[8][16 * 9];
  };
  __shared__ Memory shared;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int ch = blockIdx.x * 32 + (tid % 4) * 8;
  // Issue contiguous 128-bit loads for the eight central columns.
  // Wide strips also stage the halo, explicitly zeroing image borders.
  // Small images keep the boundary test in the column reader.
  if (ch < C) {
    auto stage = [&](int y, int x0, bool valid) {
      int offset = (y * 10 + x0 + 1) * 4 + (tid % 4);
      int pixel = static_cast<int>(blockIdx.y) * 8 + x0;
      if (valid) {
        int idx =
            (((pixel / Side * Side + y) * Side + pixel % Side) * C + ch) / 8;
        shared.data[offset] = ApplyNhwcGrad<T16, true>(
            reinterpret_cast<const uint4 *>(post)[idx],
            reinterpret_cast<const uint4 *>(dy)[idx], mask[idx], coeff,
            coeff + C, coeff + 2 * C, ch);
      } else
        shared.data[offset] = {};
    };
#pragma unroll
    for (int y = tid / 32; y < Side; y += 4) stage(y, (tid / 4) % 8, true);
    if constexpr (Side > 8) {
      int x0 = (tid / 4) % 2 ? 8 : -1;
#pragma unroll
      for (int y = tid / 8; y < Side; y += 16)
        stage(y, x0,
              static_cast<unsigned>(static_cast<int>(blockIdx.y * 8) % Side +
                                    x0) < Side);
    }
  }
  __syncthreads();
  int col = blockIdx.y * 8 + threadIdx.y, pair = blockIdx.x * 16 + threadIdx.x;
  float2 sums[9] = {};
  float4 bn[2] = {};
  if (pair < C / 2)
    DepthwiseNhwcColumn<T16, S, true, true, int, true, true, false, 4>(
        dy, w, nullptr, dx, col, pair, C / 2, Side * S, Side * S, Side, Side, x,
        sums, affine, shared.data, mean, bn);
  // Combine the two input BN gradient sums across the same eight
  // columns as the filter gradient. Finish reading data before reuse.
  StoreColumnSums<S>(bn[0], stats, pair, C, bn[1]);
  StoreNhwcGrad<16, 8>(sums, partial, C, shared.store);
}

template <bool Backward>
void LaunchNhwcColumns(const T &x, const T &w, const T &bias, const T &y, int N,
                       int C, int H, int W, int Oh, int Ow, int stride,
                       cudaStream_t st) {
  const int pairs = C / 2;
  const int blocks = DivUp(int64_t(N) * Ow * pairs, kThreads);
  auto launch = [&](const auto *in, auto offset) {
    using Index = decltype(offset);
    using V = std::remove_const_t<std::remove_pointer_t<decltype(in)>>;
    const auto *weight = static_cast<const V *>(w->DataPtr());
    const auto *b = bias ? static_cast<const V *>(bias->DataPtr()) : nullptr;
    auto *out = static_cast<V *>(y->DataPtr());
    if (stride == 1)
      DepthwiseNhwcColumns<V, 1, Backward, Index><<<blocks, kThreads, 0, st>>>(
          in, weight, b, out, N, pairs, H, W, Oh, Ow);
    else
      DepthwiseNhwcColumns<V, 2, Backward, Index><<<blocks, kThreads, 0, st>>>(
          in, weight, b, out, N, pairs, H, W, Oh, Ow);
  };
  // Keep pixel offsets and the column division in 32 bits when both
  // tensors fit. The fallback also covers large gradients with stride two.
  auto dispatch = [&](const auto *in) {
    if (x->NumElements() <= INT32_MAX && y->NumElements() <= INT32_MAX)
      launch(in, int{});
    else
      launch(in, int64_t{});
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    dispatch(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
  else
    dispatch(static_cast<const __half *>(x->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
}

template <typename T16, int S, int Width, int Rows>
__global__ void DepthwiseDw3x3NhwcPairs(const T16 *__restrict__ x,
                                        const T16 *__restrict__ dy,
                                        float *__restrict__ partial, int N,
                                        int C, int H, int W, int Oh, int Ow,
                                        int split_m) {
  using Pair = typename Vec2Type<T16>::type;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int pair = blockIdx.x * Width + tx;
  const int sp = blockIdx.y, c2 = C / 2;
  const int r0 = static_cast<int>(int64_t(sp) * N * Oh / split_m);
  const int r1 = static_cast<int>(int64_t(sp + 1) * N * Oh / split_m);
  float2 sums[9] = {};
  const float2 zero = {0.f, 0.f};
  if (pair < c2) {
    for (int r = r0 + ty; r < r1; r += Rows) {
      const int n = r / Oh, cy = (r - n * Oh) * S;
      const auto *row = reinterpret_cast<const Pair *>(x) +
                        (int64_t(n) * H + cy) * W * c2 + pair;
      const auto *grad =
          reinterpret_cast<const Pair *>(dy) + int64_t(r) * Ow * c2 + pair;
      auto read = [&](int ky, int col) -> float2 {
        if (static_cast<unsigned>(cy + ky - 1) >= static_cast<unsigned>(H) ||
            static_cast<unsigned>(col) >= static_cast<unsigned>(W))
          return zero;
        return Vec2Type<T16>::ToFloat2(row[((ky - 1) * W + col) * c2]);
      };
      float2 l[3] = {}, m[3];
#pragma unroll
      for (int ky = 0; ky < 3; ++ky) m[ky] = read(ky, 0);
#pragma unroll 2
      for (int ox = 0; ox < Ow; ++ox) {
        float2 g = Vec2Type<T16>::ToFloat2(grad[ox * c2]);
#pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
          float2 h = read(ky, ox * S + 1);
          float2 p[3] = {l[ky], m[ky], h};
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            float2 &d = sums[ky * 3 + k];
            d.x = fmaf(p[k].x, g.x, d.x);
            d.y = fmaf(p[k].y, g.y, d.y);
          }
          if constexpr (S == 1) {
            l[ky] = m[ky];
            m[ky] = h;
          } else {
            l[ky] = h;
            m[ky] = read(ky, 2 * ox + 2);
          }
        }
      }
    }
  }
  StoreNhwcGrad<Width, Rows>(sums, partial, C);
}

// Thread-local horizontal tiles. Each lane reuses the two inner neighbours of
// four consecutive outputs. Keep ky, kx order in both directions so no
// reduction is reassociated across a ReLU6 boundary.
template <int Stride>
__device__ __forceinline__ void DepthwiseStrip(const float *row, int col,
                                               int width, float4 (&v)[3]) {
  float4 p = *reinterpret_cast<const float4 *>(row);
  float left = col > 0 ? row[-1] : 0.f;
  if constexpr (Stride == 1) {
    v[0] = make_float4(left, p.x, p.y, p.z);
    v[1] = p;
    v[2] = make_float4(p.y, p.z, p.w, col + 4 < width ? row[4] : 0.f);
  } else {
    float4 q = *reinterpret_cast<const float4 *>(row + 4);
    v[0] = make_float4(left, p.y, p.w, q.y);
    v[1] = make_float4(p.x, p.z, q.x, q.z);
    v[2] = make_float4(p.y, p.w, q.y, q.w);
  }
}

template <bool Backward, int Stride = 1>
__global__ void DepthwiseRow4(const float *__restrict__ x,
                              const float *__restrict__ w,
                              const float *__restrict__ bias,
                              float *__restrict__ y, int C, int H, int W,
                              int tiles) {
  int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (tile >= tiles) return;
  int row = tile / (W / (4 * Stride));
  int plane = row / (H / Stride);
  int c = plane % C;
  int iy = row * Stride - plane * H;
  int ix = tile * 4 * Stride - row * W;
  int base = (plane * H + iy) * W + ix;
  float b = bias ? bias[c] : 0.f;
  float4 a = make_float4(b, b, b, b);
#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    int d = Backward ? (1 - ky) : (ky - 1);
    if (static_cast<unsigned>(iy + d) >= static_cast<unsigned>(H)) continue;
    float4 v[3];
    DepthwiseStrip<Stride>(x + base + d * W, ix, W, v);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      float f = w[c * 9 + ky * 3 + k];
      float4 t = v[Backward ? 2 - k : k];
      a.x = __fmaf_rn(t.x, f, a.x);
      a.y = __fmaf_rn(t.y, f, a.y);
      a.z = __fmaf_rn(t.z, f, a.z);
      a.w = __fmaf_rn(t.w, f, a.w);
    }
  }
  reinterpret_cast<float4 *>(y)[tile] = a;
}

// For stride two every 2x2 input region uses just four upstream gradients.
__global__ void DepthwiseDxStride2(const float *__restrict__ dy,
                                   const float *__restrict__ w,
                                   float *__restrict__ dx, int C, int Oh,
                                   int Ow, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int row = i / Ow, p = row / Oh;
  bool right = (i + 1 - row * Ow < Ow), bottom = (row + 1 - p * Oh < Oh);
  const float *f = w + (p % C) * 9;
  float s = dy[i], e = right ? dy[i + 1] : 0.f;
  float t = bottom ? dy[i + Ow] : 0.f,
        u = bottom && right ? dy[i + Ow + 1] : 0.f;
  auto out = reinterpret_cast<float2 *>(dx) + i + row * Ow;
  out[0] = make_float2(s * f[4], __fmaf_rn(s, f[5], e * f[3]));
  out[Ow] = make_float2(
      __fmaf_rn(s, f[7], t * f[1]),
      __fmaf_rn(s, f[8], __fmaf_rn(e, f[6], __fmaf_rn(t, f[2], u * f[0]))));
}

template <int S>
__global__ void DepthwiseFwd3x3Kernel(const float *__restrict__ x,
                                      const float *__restrict__ w,
                                      const float *__restrict__ bias,
                                      float *__restrict__ y, int N, int C,
                                      int H, int W, int Oh, int Ow) {
  const int64_t total = int64_t(N) * C * Oh * Ow;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ox = static_cast<int>(idx % Ow);
  int64_t t = idx / Ow;
  const int oy = static_cast<int>(t % Oh);
  t /= Oh;
  const int c = static_cast<int>(t % C);
  const int n = static_cast<int>(t / C);
  const float *xp = x + (size_t(n) * C + c) * H * W;
  const float *wp = w + c * 9;
  const int iy0 = oy * S - 1, ix0 = ox * S - 1;
  float sum = bias ? __ldg(bias + c) : 0.f;
#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    const int iy = iy0 + ky;
    if (static_cast<unsigned>(iy) >= static_cast<unsigned>(H)) continue;
    const float *row = xp + iy * W;
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
      const int ix = ix0 + kx;
      if (static_cast<unsigned>(ix) < static_cast<unsigned>(W)) {
        float wv = __ldg(wp + ky * 3 + kx);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(row[ix]), "f"(wv));
      }
    }
  }
  y[idx] = sum;
}

template <int S>
__global__ void DepthwiseDx3x3Kernel(const float *__restrict__ dy,
                                     const float *__restrict__ w,
                                     float *__restrict__ dx, int N, int C,
                                     int H, int W, int Oh, int Ow) {
  const int64_t total = int64_t(N) * C * H * W;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ix = static_cast<int>(idx % W);
  int64_t t = idx / W;
  const int iy = static_cast<int>(t % H);
  t /= H;
  const int c = static_cast<int>(t % C);
  const int n = static_cast<int>(t / C);
  const float *g = dy + (size_t(n) * C + c) * Oh * Ow;
  const float *wp = w + c * 9;
  float sum = 0.f;
  if constexpr (S == 1) {
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int oy = iy + 1 - ky;
      if (static_cast<unsigned>(oy) >= static_cast<unsigned>(Oh)) continue;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int ox = ix + 1 - kx;
        if (static_cast<unsigned>(ox) < static_cast<unsigned>(Ow)) {
          float wv = __ldg(wp + ky * 3 + kx);
          asm("fma.rn.f32 %0, %1, %2, %0;"
              : "+f"(sum)
              : "f"(g[oy * Ow + ox]), "f"(wv));
        }
      }
    }
  } else {
    const int py = (iy + 1) & 1, px = (ix + 1) & 1;
#pragma unroll
    for (int ky = py; ky < 3; ky += 2) {
      const int oy = (iy + 1 - ky) >> 1;
      if (static_cast<unsigned>(oy) >= static_cast<unsigned>(Oh)) continue;
#pragma unroll
      for (int kx = px; kx < 3; kx += 2) {
        const int ox = (ix + 1 - kx) >> 1;
        if (static_cast<unsigned>(ox) < static_cast<unsigned>(Ow)) {
          float wv = __ldg(wp + ky * 3 + kx);
          asm("fma.rn.f32 %0, %1, %2, %0;"
              : "+f"(sum)
              : "f"(g[oy * Ow + ox]), "f"(wv));
        }
      }
    }
  }
  dx[idx] = sum;
}

template <int Splits = 0>
__device__ __forceinline__ void StoreDepthwiseGrad(float (&acc)[9],
                                                   float *partial, int sp,
                                                   int C, int c) {
  __shared__ float smem[Splits ? 16 : 8][9];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (lane == 0) smem[warp][k] = v;
  }
  __syncthreads();
  const int nwarps = Splits ? 8 : blockDim.x >> 5;
  if (threadIdx.x < 9) {
    float total = 0.f;
#pragma unroll
    for (int fold = 0; fold < (Splits ? Splits : 1); fold++) {
      float s = 0.f;
      for (int w = 0; w < nwarps; ++w) s += smem[fold * 8 + w][threadIdx.x];
      if constexpr (Splits)
        total += s;
      else
        total = s;
    }
    partial[(size_t(Splits ? 0 : sp) * C + c) * 9 + threadIdx.x] = total;
  }
}

// Reconstruct the BN/ReLU6 image in registers. The order of the scale
// and inverse-standard-deviation multiplications matches BnStoreForward.
struct BnParams {
  const float *mean, *inv, *scale, *bias;
};
struct Normalize6 {
  float mu, iv, w, b;
  __device__ float operator()(float x) const {
    return PtxClamp(fmaf((x - mu) * w, iv, b), 6.f);
  }
  __device__ float4 operator()(float4 x) const {
    return make_float4((*this)(x.x), (*this)(x.y), (*this)(x.z), (*this)(x.w));
  }
  __device__ static Normalize6 Load(BnParams p, int ch, bool single = false) {
    if (single) {
      float2 ab =
          BnSingleAffine(p.mean[ch], p.inv[ch], p.scale[ch], p.bias[ch]);
      return {0.f, ab.x, 1.f, ab.y};
    }
    return {p.mean[ch], p.inv[ch], p.scale[ch], p.bias[ch]};
  }
  __device__ static float Derivative(float x, float g) {
    return x > 0.f && x < 6.f ? g : 0.f;
  }
};

struct DepthwisePost {
  float *out, *rm, *rv, *mean, *inv;
  const float *scale, *bias;
  int64_t *counter;
  uint8_t *mask;
  float momentum, eps;
};

// At most 8192 input pixels per channel fit in 32 KiB. Keep the rounded
// activations in CTA memory, then gather each 3x3 patch in filter order.
template <int Steps, int Side = 0>
__global__ void BnSingleDepthwise(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, const float *__restrict__ scale,
    const float *__restrict__ bias, float *__restrict__ rm,
    float *__restrict__ rv, float *__restrict__ mean, float *__restrict__ inv,
    int64_t *__restrict__ counter, int channels, int shift, int stride,
    float momentum, float eps, DepthwisePost after = {}) {
  if constexpr (Side) {
    // With stride one the channel layout used by both reductions is
    // identical. Each thread already owns the samples for the second BN.
    static_assert(Side == 4 || Side == 8);
    shift = Side == 8 ? 3 : 2;
    stride = 1;
  }
  constexpr int count = 512 * Steps;
  __shared__ float pixels[count];
  int side = 1 << shift, spatial = side * side;
  float v[Steps];
  float2 ab = BnSingleMoments(x, scale, bias, rm, rv, mean, inv, counter,
                              channels, spatial, momentum, eps, v);
#pragma unroll
  for (int j = 0; j < Steps; ++j)
    pixels[j * 512 + threadIdx.x] = PtxClamp(fmaf(ab.x, v[j], ab.y), 6.f);
  __syncthreads();
  // Each plane divides 512, so the lane's row and column are
  // unchanged across the loop. A new iteration advances whole images.
  const int log_out = shift - (stride == 2), width = 1 << log_out;
  const int ch = blockIdx.x, lane = threadIdx.x;
  const int batch = lane >> (2 * log_out);
  const int row = ((lane >> log_out) & (width - 1)) * stride;
  const int col = (lane & (width - 1)) * stride;
  const int offset =
      (batch * channels + ch) * width * width + (lane & (width * width - 1));
  const int pixel = batch * spatial + row * side + col;
  const int step = 512 * stride * stride;
#pragma unroll
  for (int j = 0; j < Steps && (stride == 1 || lane + j * 512 < count / 4);
       j++) {
    float val = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      int dr = k / 3 - 1, dc = k % 3 - 1;
      float z = unsigned(row + dr) < side && unsigned(col + dc) < side
                    ? pixels[pixel + j * step + dr * side + dc]
                    : 0.f;
      val = __fmaf_rn(z, w[ch * 9 + k], val);
    }
    y[offset + j * channels * 512] = val;
    if constexpr (Side) v[j] = val;
  }
  if constexpr (Side) {
    float2 cd = BnSingleMoments<Steps, true>(
        nullptr, after.scale, after.bias, after.rm, after.rv, after.mean,
        after.inv, after.counter, channels, spatial, after.momentum, after.eps,
        v);
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
      int i = offset + j * channels * 512;
      float z = PtxClamp(fmaf(cd.x, v[j], cd.y), 6.f);
      unsigned bits = __ballot_sync(0xffffffff, z > 0.f && z < 6.f);
      if (!(lane & 3)) after.mask[i / 4] = (bits >> (lane & 28)) & 15;
      after.out[i] = z;
    }
  }
}

// Groups of lanes hold whole input rows. Exchange the two horizontal
// neighbours after activation, then pad the boundaries with zeros.
template <int Side, int S, bool Plane = false>
__global__ void BnDepthwiseRow(const float4 *__restrict__ x,
                               const float *__restrict__ w,
                               float4 *__restrict__ y, BnParams params, int c) {
  constexpr int width = Side / (4 * S), rows = Side / S;
  int i, plane, ch;
  if constexpr (Plane) {
    ch = blockIdx.x;
    plane = blockIdx.y * c + ch;
    i = plane * (rows * width) + threadIdx.x;
  } else {
    i = blockIdx.x * blockDim.x + threadIdx.x;
    plane = i / (rows * width);
    ch = plane % c;
  }
  int row = (i / width % rows) * S, col = i % width;
  auto bn = Normalize6::Load(params, ch);
  float4 sum = {};
#pragma unroll
  for (int ky = 0; ky < 3; ky++) {
    int line = row + ky - 1;
    int offset = (plane * Side + line) * (Side / 4) + col * S;
    bool valid = unsigned(line) < Side;
    float4 p = valid ? bn(x[offset]) : make_float4(0, 0, 0, 0);
    float4 q = p;
    if constexpr (S == 2)
      q = valid ? bn(x[offset + 1]) : make_float4(0, 0, 0, 0);
    float prev = __shfl_up_sync(0xffffffff, q.w, 1, width);
    if (!col) prev = 0;
    float4 v[3];
    if constexpr (S == 1) {
      float next = __shfl_down_sync(0xffffffff, p.x, 1, width);
      v[0] = make_float4(prev, p.x, p.y, p.z);
      v[1] = p;
      v[2] = make_float4(p.y, p.z, p.w, col + 1 < width ? next : 0.f);
    } else {
      v[0] = make_float4(prev, p.y, p.w, q.y);
      v[1] = make_float4(p.x, p.z, q.x, q.z);
      v[2] = make_float4(p.y, p.w, q.y, q.w);
    }
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float f = w[ch * 9 + ky * 3 + j];
      sum.x = __fmaf_rn(v[j].x, f, sum.x);
      sum.y = __fmaf_rn(v[j].y, f, sum.y);
      sum.z = __fmaf_rn(v[j].z, f, sum.z);
      sum.w = __fmaf_rn(v[j].w, f, sum.w);
    }
  }
  y[i] = sum;
}

struct PostGrad {
  const float4 *input;
  const uint8_t *mask;
  const float *mean, *inv, *scale;
  const float2 *coeff;
  __device__ float4 operator()(int i, int ch, float4 dy) const {
    return ApplyBnGrad(input[i], MaskGrad4(dy, mask[i]), mean[ch], inv[ch],
                       scale[ch], coeff[ch]);
  }
};

template <bool Normalize>
__device__ __forceinline__ float4 DepthwisePatchGrad(float4 a, const float *f,
                                                     const float *gbase,
                                                     int row, int col, int h,
                                                     int width, Normalize6 bn,
                                                     float (&grad)[9]) {
  float4 out = {};
  if constexpr (Normalize) a = bn(a);
#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    int sy = row + 1 - ky;
    if (static_cast<unsigned>(sy) >= static_cast<unsigned>(h)) continue;
    float4 v[3];
    DepthwiseStrip<1>(gbase + (1 - ky) * width, col, width, v);
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
      int k = ky * 3 + kx;
      float4 g = v[2 - kx];
      out.x = __fmaf_rn(g.x, f[k], out.x);
      out.y = __fmaf_rn(g.y, f[k], out.y);
      out.z = __fmaf_rn(g.z, f[k], out.z);
      out.w = __fmaf_rn(g.w, f[k], out.w);
      grad[k] = fmaf(a.x, g.x, grad[k]);
      grad[k] = fmaf(a.y, g.y, grad[k]);
      grad[k] = fmaf(a.z, g.z, grad[k]);
      grad[k] = fmaf(a.w, g.w, grad[k]);
    }
  }
  if constexpr (Normalize) {
    out.x = Normalize6::Derivative(a.x, out.x);
    out.y = Normalize6::Derivative(a.y, out.y);
    out.z = Normalize6::Derivative(a.z, out.z);
    out.w = Normalize6::Derivative(a.w, out.w);
  }
  return out;
}

// Index the weight gradient by input coordinates. Each tap uses the
// same upstream sample for dW and dX. The nine FMAs for dX stay in
// filter order, and every block writes its own partial filter.
template <int Stride, bool Normalize, int PostSide = 0>
__global__ void DepthwiseGradients(const float *__restrict__ x,
                                   const float *__restrict__ w,
                                   const float *__restrict__ dy,
                                   float *__restrict__ dx,
                                   float *__restrict__ partial, int n, int c,
                                   int h, int width, int split, BnParams params,
                                   PostGrad post = {}, int first_channel = 0) {
  int ch = blockIdx.x + first_channel, sp = blockIdx.y;
  Normalize6 bn{};
  if constexpr (Normalize)
    bn = Normalize6::Load(params, ch, n * h * width <= 8192);
  int first = int64_t(sp) * n / split, last = int64_t(sp + 1) * n / split;
  if constexpr (PostSide) h = width = PostSide;
  int tiles = h * width / 4;
  const float *f = w + ch * 9;
  float grad[9] = {};
  for (int t = threadIdx.x; t < (last - first) * tiles; t += blockDim.x) {
    int dn = t / tiles, offset = t - dn * tiles, plane = (first + dn) * c + ch;
    int i = plane * tiles + offset;
    if constexpr (Stride == 1) {
      int row = offset / (width / 4), col = offset * 4 - row * width;
      const float *gbase = dy + i * 4;
      if constexpr (PostSide) {
        // Eligible shapes assign a whole number of 256-thread blocks
        // to each split. Each plane lies entirely within a block, so both
        // barriers are uniform and all neighbors are present.
        __shared__ float4 upstream[kThreads];
        auto g = post(i, ch, reinterpret_cast<const float4 *>(dy)[i]);
        __syncthreads();
        upstream[threadIdx.x] = g;
        __syncthreads();
        gbase = reinterpret_cast<const float *>(upstream + threadIdx.x);
      }
      reinterpret_cast<float4 *>(dx)[i] =
          DepthwisePatchGrad<Normalize>(reinterpret_cast<const float4 *>(x)[i],
                                        f, gbase, row, col, h, width, bn, grad);

    } else {
      int ow = width / 2, row = offset / ow, col = offset - row * ow;
      int base = i + (plane * (h / 2) + row) * ow;
      bool right = col + 1 < ow, bottom = row + 1 < h / 2;
      float s = dy[i], e = right ? dy[i + 1] : 0.f;
      float r = bottom ? dy[i + ow] : 0.f,
            u = right && bottom ? dy[i + ow + 1] : 0.f;
      float2 a = reinterpret_cast<const float2 *>(x)[base];
      float2 b = reinterpret_cast<const float2 *>(x)[base + ow];
      auto out = reinterpret_cast<float2 *>(dx) + base;
      float2 top = make_float2(s * f[4], __fmaf_rn(s, f[5], e * f[3]));
      float2 bottom_row = make_float2(
          __fmaf_rn(s, f[7], r * f[1]),
          __fmaf_rn(s, f[8], __fmaf_rn(e, f[6], __fmaf_rn(r, f[2], u * f[0]))));
      if constexpr (Normalize) {
        a = make_float2(bn(a.x), bn(a.y));
        b = make_float2(bn(b.x), bn(b.y));
        top.x = Normalize6::Derivative(a.x, top.x);
        top.y = Normalize6::Derivative(a.y, top.y);
        bottom_row.x = Normalize6::Derivative(b.x, bottom_row.x);
        bottom_row.y = Normalize6::Derivative(b.y, bottom_row.y);
      }
      out[0] = top;
      out[ow] = bottom_row;
      grad[0] = fmaf(b.y, u, grad[0]);
      grad[1] = fmaf(b.x, r, grad[1]);
      grad[2] = fmaf(b.y, r, grad[2]);
      grad[3] = fmaf(a.y, e, grad[3]);
      grad[4] = fmaf(a.x, s, grad[4]);
      grad[5] = fmaf(a.y, s, grad[5]);
      grad[6] = fmaf(b.y, e, grad[6]);
      grad[7] = fmaf(b.x, s, grad[7]);
      grad[8] = fmaf(b.y, s, grad[8]);
    }
  }
  StoreDepthwiseGrad(grad, partial, sp, c, ch);
}

// Keep both BN gradients and the intervening depthwise stencil in one
// block. Each 256-thread half computes exactly the same dW partial as
// the corresponding block in DepthwiseGradients.
template <int Side, int Steps>
__global__ void DepthwiseChannelBackward(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ dy, float *__restrict__ dx,
    float *__restrict__ dw, int channels, BnParams before, PostGrad after,
    float *dgamma, float *dbeta, float *dscale, float *dbias) {
  constexpr int area = Side * Side, count = Steps * 512;
  constexpr int splits = (count + 4095) / 4096, tiles = count / 4 / splits;
  static_assert((Side == 4 || Side == 8) && splits <= 2 && tiles % 32 == 0);
  __shared__ float4 pre[count / 4];
  BnChannelBackward<area, Steps, true, BnBuffer::kLocalOutput>(
      reinterpret_cast<const float *>(after.input), dy, after.mask, after.mean,
      after.inv, after.scale, reinterpret_cast<float *>(pre), dscale, dbias,
      channels, area, nullptr);
  __syncthreads();
  int ch = blockIdx.x, tid = threadIdx.x;
  auto bn = Normalize6::Load(before, ch, true);
  float grad[9] = {};
  if (tid < splits * 256) {
    int part = tid / 256;
    for (int t = tid % 256; t < tiles; t += 256) {
      int q = part * tiles + t;
      int row = q * 4 / Side % Side, col = q * 4 % Side;
      int i = (q * 4 / area * channels + ch) * (area / 4) + q % (area / 4);
      auto v = DepthwisePatchGrad<true>(
          reinterpret_cast<const float4 *>(x)[i], w + ch * 9,
          reinterpret_cast<const float *>(pre + q), row, col, Side, Side, bn,
          grad);
      // Every plane is contained in one warp. Finish all reads from the
      // surrounding 3x3 patches before overwriting the upstream gradient.
      __syncwarp();
      pre[q] = v;
    }
  }
  // StoreDepthwiseGrad synchronizes the entire block before summing taps.
  StoreDepthwiseGrad<splits>(grad, dw, 0, channels, ch);
  BnChannelBackward<area, Steps, false, BnBuffer::kLocalInput>(
      x, reinterpret_cast<const float *>(pre), nullptr, before.mean, before.inv,
      before.scale, dx, dgamma, dbeta, channels, area, nullptr);
}

template <int Stride>
__global__ void DepthwiseDwRow4(const float *__restrict__ x,
                                const float *__restrict__ dy,
                                float *__restrict__ partial, int N, int C,
                                int H, int W, int split_n) {
  const int c = blockIdx.x, sp = blockIdx.y;
  const int n0 = int64_t(sp) * N / split_n, n1 = int64_t(sp + 1) * N / split_n;
  const int area = (H / Stride) * (W / Stride), tiles = area / 4;
  float acc[9] = {};
  for (int t = threadIdx.x; t < (n1 - n0) * tiles; t += blockDim.x) {
    int dn = t / tiles, offset = 4 * (t - dn * tiles);
    int y = (offset / (W / Stride)) * Stride,
        col = offset * Stride - (y / Stride) * W;
    int plane = (n0 + dn) * C + c;
    int base = (plane * H + y) * W + col;
    float4 g = *reinterpret_cast<const float4 *>(dy + plane * area + offset);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      if (static_cast<unsigned>(y + r - 1) >= static_cast<unsigned>(H))
        continue;
      float4 v[3];
      DepthwiseStrip<Stride>(x + base + (r - 1) * W, col, W, v);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        float &s = acc[r * 3 + j];
        s = fmaf(v[j].x, g.x, s);
        s = fmaf(v[j].y, g.y, s);
        s = fmaf(v[j].z, g.z, s);
        s = fmaf(v[j].w, g.w, s);
      }
    }
  }
  StoreDepthwiseGrad(acc, partial, sp, C, c);
}

template <int S>
__global__ void DepthwiseDw3x3PartialKernel(const float *__restrict__ x,
                                            const float *__restrict__ dy,
                                            float *__restrict__ partial, int N,
                                            int C, int H, int W, int Oh, int Ow,
                                            int split_n) {
  const int c = blockIdx.x;
  const int sp = blockIdx.y;
  const int n0 = (sp * N) / split_n;
  const int n1 = ((sp + 1) * N) / split_n;
  const int hw = H * W, ohw = Oh * Ow;
  float acc[9] = {};
  const int count = (n1 - n0) * ohw;
  for (int idx = threadIdx.x; idx < count; idx += blockDim.x) {
    const int dn = idx / ohw;
    const int rem = idx - dn * ohw;
    const int n = n0 + dn;
    const int oy = rem / Ow, ox = rem - oy * Ow;
    const float g = dy[(size_t(n) * C + c) * ohw + rem];
    const float *xp = x + (size_t(n) * C + c) * hw;
    const int iy0 = oy * S - 1, ix0 = ox * S - 1;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int iy = iy0 + ky;
      if (static_cast<unsigned>(iy) >= static_cast<unsigned>(H)) continue;
      const float *row = xp + iy * W;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int ix = ix0 + kx;
        if (static_cast<unsigned>(ix) < static_cast<unsigned>(W)) {
          asm("fma.rn.f32 %0, %1, %2, %0;"
              : "+f"(acc[ky * 3 + kx])
              : "f"(row[ix]), "f"(g));
        }
      }
    }
  }
  StoreDepthwiseGrad(acc, partial, sp, C, c);
}

}  // namespace
}  // namespace infini_train::kernels::cuda
