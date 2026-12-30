#pragma once

// NCHW direct convolution, pointwise gradients, and stride-two patches.

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "infini_train/src/kernels/cuda/vision/common.cuh"

namespace infini_train::kernels::cuda {
namespace {

__device__ __forceinline__ void CopyTile4(void *dst, const void *src,
                                          bool valid = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address),
               "l"(src), "r"(bytes)
               : "memory");
#else
  *reinterpret_cast<float4 *>(dst) =
      valid ? *reinterpret_cast<const float4 *>(src) : make_float4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void CommitTile() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void WaitForTile() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
  __syncthreads();
}
enum class Sampling { Dense, Down, Up, Add, Accumulate };
// Map the linear position of a square, power-of-two output plane to
// the even pixel of its 2x2 cell, without a materialized strided tensor.
__device__ __forceinline__ int EvenPixel(int index, int side) {
  return 4 * index - 2 * (index & (side - 1));
}
__device__ __forceinline__ void LoadEven4(float *shared, const float *src,
                                          int index, int side) {
  const auto *in =
      reinterpret_cast<const float4 *>(src + EvenPixel(index, side));
  float4 a = in[0], b = in[1];
  *reinterpret_cast<float4 *>(shared) = make_float4(a.x, a.z, b.x, b.z);
}
bool CanProject(const T &x, const T &w, const T &y, int n, int ci, int co,
                int h, int width, int side) {
  return n >= 16 && h == width && h == 2 * side &&
         (side == 4 || side == 8 || side == 16 || side == 32) && ci % 64 == 0 &&
         co % 64 == 0 && ci / 64 <= 65535 && co / 64 <= 65535 &&
         (n % 4 == 0 || side >= 8) && x->NumElements() <= INT32_MAX &&
         w->NumElements() <= INT32_MAX && y->NumElements() <= INT32_MAX &&
         !((reinterpret_cast<uintptr_t>(x->DataPtr()) |
            reinterpret_cast<uintptr_t>(w->DataPtr()) |
            reinterpret_cast<uintptr_t>(y->DataPtr())) &
           15);
}
template <int M, int N, int K, int NR = 4, bool Single = false,
          Sampling Mode = Sampling::Dense>
__global__ void DirectPoint(const float *__restrict__ x,
                            const float *__restrict__ wt,
                            float *__restrict__ out, int ci, int co, int s) {
  constexpr int MR = 4, T = M * N / (MR * NR);
  int side = 1 << ((__ffs(s) - 1) / 2);
  int tid = threadIdx.x;
  int m0 = blockIdx.x * M, n0 = blockIdx.y * N;
  int tm = tid % (M / MR) * MR, tn = tid / (M / MR) * NR;
  __shared__ __align__(16) float tile_a[Single ? 1 : 2][K][M];
  __shared__ __align__(16) float tile_b[Single ? 1 : 2][K][N];
  auto load = [&](int k, int slot) {
#pragma unroll
    for (int q = tid; q < K * M / 4; q += T) {
      int p = m0 + q * 4 % M, im = p >> (__ffs(s) - 1);
      auto *dst = tile_a[slot][q * 4 / M] + q * 4 % M;
      int idx = (im * ci + k + q * 4 / M) * s + (p & (s - 1));
      if constexpr (Mode == Sampling::Down)
        LoadEven4(dst, x, idx, side);
      else
        CopyTile4(dst, x + idx);
    }
#pragma unroll
    for (int q = tid; q < K * N / 4; q += T) {
      int ch = n0 + q * 4 % N;
      CopyTile4(tile_b[slot][q * 4 / N] + q * 4 % N,
                wt + ((k + q * 4 / N) * co + (ch < co ? ch : 0)), ch < co);
    }
    CommitTile();
  };
  float acc[NR][MR] = {};
  load(0, 0);
  for (int k = 0; k < (Single ? K : ci); k += K) {
    int slot = k / K % 2;
    WaitForTile();
    if (!Single && k + K < ci) load(k + K, 1 - slot);
#pragma unroll
    for (int q = 0; q < K; ++q) {
      float a[MR], b[NR];
#pragma unroll
      for (int j = 0; j < MR; ++j) a[j] = tile_a[slot][q][tm + j];
#pragma unroll
      for (int j = 0; j < NR; ++j) b[j] = tile_b[slot][q][tn + j];
#pragma unroll
      for (int i = 0; i < NR; ++i) {
#pragma unroll
        for (int j = 0; j < MR; ++j)
          acc[i][j] = __fmaf_rn(a[j], b[i], acc[i][j]);
      }
    }
  }
  int p = m0 + tm, im = p >> (__ffs(s) - 1);
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    if (n0 + tn + i >= co) continue;
    int off = (im * co + n0 + tn + i) * s + (p & (s - 1));
    if constexpr (Mode == Sampling::Add) {
      auto *dst = reinterpret_cast<float4 *>(out + EvenPixel(off, side));
      auto a = dst[0], b = dst[1];
      a.x += acc[i][0];
      a.z += acc[i][1];
      b.x += acc[i][2];
      b.z += acc[i][3];
      dst[0] = a;
      dst[1] = b;
    } else if constexpr (Mode == Sampling::Up) {
      auto *dst = reinterpret_cast<float4 *>(out + EvenPixel(off, side));
      dst[0] = make_float4(acc[i][0], 0, acc[i][1], 0);
      dst[1] = make_float4(acc[i][2], 0, acc[i][3], 0);
      dst[side / 2] = dst[side / 2 + 1] = make_float4(0, 0, 0, 0);
    } else {
      auto *dst = reinterpret_cast<float4 *>(out + off);
      auto v = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
      if constexpr (Mode == Sampling::Accumulate) {
        auto skip = *dst;
        v.x += skip.x;
        v.y += skip.y;
        v.z += skip.z;
        v.w += skip.w;
      }
      *dst = v;
    }
  }
}

template <bool Forward, bool Add = false>
void ProjectPointwise(const T &x, const T &w, const T &y, int n, int in,
                      int out, int area, cudaStream_t st) {
  Scratch wt(w, Forward ? w->SizeInBytes() : 0);
  if constexpr (Forward) LaunchNchwToNhwc(F(w), wt.fget(), 1, out, in, st);
  constexpr auto mode =
      Forward ? Sampling::Down : (Add ? Sampling::Add : Sampling::Up);
  DirectPoint<64, 64, 16, 4, false, mode>
      <<<dim3(n * area / 64, out / 64), 256, 0, st>>>(
          F(x), Forward ? wt.fget() : F(w), F(y), in, out, area);
  CUDA_CHECK(cudaGetLastError());
}

bool CanUsePointwise(const T &x, const T &w, const T &y, int in, int out,
                     int spatial) {
  if (in % 8 || out % 8 || spatial % 4 || (spatial & (spatial - 1)) ||
      out > 32 * 65535 || x->NumElements() > INT32_MAX ||
      y->NumElements() > INT32_MAX || w->NumElements() > INT32_MAX ||
      (reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) ||
      (reinterpret_cast<uintptr_t>(w->DataPtr()) & 15))
    return false;
  return (x->NumElements() / in) % 64 == 0;
}

template <bool Forward, bool Add = false>
bool TryPointwise(const T &x, const T &w, const T &y, int in, int out,
                  int spatial, cudaStream_t st) {
  if (!CanUsePointwise(x, w, y, in, out, spatial)) return false;
  int pixels = x->NumElements() / in;
  Scratch wt(w, Forward ? w->NumElements() * sizeof(float) : 0);
  const float *filter = F(w);
  if constexpr (Forward) {
    LaunchNchwToNhwc(F(w), wt.fget(), 1, out, in, st);
    filter = wt.fget();
  }
  // Use a wider pixel tile for narrow projections, and more channels per
  // thread for expansions. Only the last output tile needs bounds checks.
  auto launch = [&]<int M, int N, int K, int NR = 4, bool Single = false>() {
    constexpr int threads = M * N / (4 * NR);
    DirectPoint<M, N, K, NR, Single,
                Add ? Sampling::Accumulate : Sampling::Dense>
        <<<dim3(pixels / M, DivUp(out, N)), threads, 0, st>>>(
            F(x), filter, F(y), in, out, spatial);
  };
  if (in == 24 && out % 144 == 0) {
    launch.template operator()<64, 144, 24, 6, true>();
  } else if (in == 24 && out % 48 == 0 && pixels % 128 == 0) {
    launch.template operator()<128, 48, 24, 6, true>();
  } else if (spatial == 16 && in >= out && in >= 512 && in % 32 == 0 &&
             out % 32 == 0) {
    // A longer reduction tile amortizes the staging barrier on the
    // 4x4 bottlenecks. Keep enough blocks for the smaller channel counts.
    if (out % 64 == 0 && pixels >= 2048)
      launch.template operator()<64, 64, 32>();
    else
      launch.template operator()<64, 32, 32>();
  } else if (spatial == 16 && in < out && in % 16 == 0 && out % 64 == 0 &&
             pixels >= 2048) {
    launch.template operator()<64, 64, 16, 8>();
  } else if (pixels <= 2048 && out % 64 == 0) {
    if (in >= out && in % 16 == 0)
      launch.template operator()<64, 32, 16>();
    else
      launch.template operator()<64, 64, 8>();
  } else if (in % 16 == 0 && pixels % 128 == 0 && spatial >= 256 &&
             (out <= 32 || in < 32)) {
    if (out <= 16 && in % 24 == 0)
      launch.template operator()<128, 16, 24>();
    else if (out <= 16)
      launch.template operator()<128, 16, 16>();
    else if (out <= 24 && in % 24 == 0)
      launch.template operator()<128, 24, 24>();
    else if (out <= 24)
      launch.template operator()<128, 24, 16>();
    else
      launch.template operator()<128, 32, 16>();
  } else if (in % 16 != 0) {
    launch.template operator()<64, 96, 8, 6>();
  } else if (out % 64 == 0) {
    if (out > in)
      launch.template operator()<64, 64, 16, 8>();
    else
      launch.template operator()<64, 64, 16>();
  } else if (out % 96 == 0) {
    launch.template operator()<64, 96, 16, 6>();
  } else
    launch.template operator()<64, 32, 16>();
  CUDA_CHECK(cudaGetLastError());
  return true;
}

// Threads in each block produce Ns channels. Each thread owns M pixels
// (whole rows) in N channels, with one accumulator for each pair.
template <int Size, int KTile, int Threads, int Stride, int N, int M, int Ns>
__global__ void DirectConv3x3(const float *__restrict__ x,
                              const float *__restrict__ wt,
                              float *__restrict__ y, int ci, int co) {
  static_assert(M % Size == 0 && Ns % N == 0 && Threads % (Ns / N) == 0);
  constexpr int Pixels = Threads * M * N / Ns;
  // Skip padded FMAs at compile time. A 4x4 plane has only 100 valid
  // products per channel pair. A padded implementation performs 144.
  constexpr bool plane = Size * Size == M;
  static_assert(plane || M < Size * Size);
  constexpr int H = Size * Size < Pixels ? Size : Pixels / Size;
  constexpr int Samples = Pixels / Size / H;
  constexpr int Width = Size * Stride;
  constexpr int Rows = plane ? Width : H * Stride + (3 - Stride);
  constexpr int P = Width + (!plane && M == 16 ? 4 : 0);
  constexpr int Pitch = plane ? Width * Width : Rows * P,
                Data = Samples * Pitch;
  constexpr int Kernel = 9 * Ns;
  const int linear = blockIdx.x * Pixels;
  const int n = linear / (Size * Size);
  const int h0 = (linear / Size) % Size;
  const int c0 = blockIdx.y * Ns;
  const int id = threadIdx.x;
  // Broadcast the input strip within a warp for wide or strided rows.
  constexpr bool broadcast = plane || Stride == 2 || N < 4;
  const int p = broadcast ? id / (Ns / N) : id % (Pixels / M);
  const int c = broadcast ? id % (Ns / N) : id / (Pixels / M);
  const int img = p * M / (Size * H);
  const int row = (p * M / Size) % H;
  const int pos = img * Pitch + row * P * Stride;
  __shared__ __align__(16) float act[2][KTile][Data];
  __shared__ __align__(16) float weights[2][KTile][Kernel];
  auto load = [&](int k, int buf) {
#pragma unroll
    for (int v = id; v < KTile * Kernel / 4; v += Threads) {
      int t = v * 4;
      CopyTile4(weights[buf][t / Kernel] + t % Kernel,
                wt + (k * 9 + t / Ns) * co + c0 + t % Ns);
    }
#pragma unroll
    for (int v = id; v < KTile * Samples * Rows * Width / 4; v += Threads) {
      int it = v * 4 / Width, ix = v * 4 % Width, iy = it % Rows;
      int b = plane ? it / (KTile * Rows) : (it / Rows) % Samples;
      int ic = plane ? it / Rows % KTile : it / (Samples * Rows);
      int r = h0 * Stride + iy - (plane ? 0 : 1);
      bool ok = static_cast<unsigned>(r) < Width;
      const float *data = x + ((n + b) * ci + k + ic) * Width * Width;
      CopyTile4(act[buf][ic] + b * Pitch + iy * P + ix,
                data + (ok ? r * Width : 0) + ix, ok);
    }
    CommitTile();
  };
  float acc[N][M] = {};
  load(0, 0);
  // Prefetch the next group while consuming the current one. Accumulate
  // in input-channel, kernel-row, kernel-column order.
  for (int k = 0; k < ci; k += KTile) {
    int slot = (k / KTile) % 2;
    WaitForTile();
    if (k + KTile < ci) load(k + KTile, 1 - slot);
#pragma unroll
    for (int q = 0; q < KTile; ++q) {
      if constexpr (plane) {
        // Visit input rows in order. All output rows that use this
        // line update in increasing kernel-row order, so the FP32
        // contraction order is identical to the strip version.
        float kernel[N][9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
#pragma unroll
          for (int d = 0; d < N; ++d)
            kernel[d][j] = weights[slot][q][j * Ns + c * N + d];
        }
#pragma unroll
        for (int y0 = 0; y0 < Width; ++y0) {
          float vals[Width];
#pragma unroll
          for (int i = 0; i < Width; i += 4) {
            auto v = *reinterpret_cast<const float4 *>(act[slot][q] + pos +
                                                       y0 * Width + i);
            vals[i] = v.x;
            vals[i + 1] = v.y;
            vals[i + 2] = v.z;
            vals[i + 3] = v.w;
          }
#pragma unroll
          for (int r = 0; r < 3; r++) {
            if (y0 + 1 < r || (y0 + 1 - r) % Stride) continue;
            int oy = (y0 + 1 - r) / Stride;
            if (oy >= Size) continue;
#pragma unroll
            for (int j = 0; j < 3; j++) {
#pragma unroll
              for (int d = 0; d < N; d++) {
#pragma unroll
                for (int col = 0; col < Size; col++) {
                  int ix = col * Stride + j - 1;
                  if (ix < 0 || ix >= Width) continue;
                  acc[d][oy * Size + col] = __fmaf_rn(
                      kernel[d][r * 3 + j], vals[ix], acc[d][oy * Size + col]);
                }
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          const float *a = act[slot][q] + pos + r * P;
          constexpr int L = M * Stride;
          float in[L];
#pragma unroll
          for (int i = 0; i < L; i += 4) {
            float4 vec = *reinterpret_cast<const float4 *>(
                a + (i / Width) * P * Stride + i % Width);
            in[i] = vec.x;
            in[i + 1] = vec.y;
            in[i + 2] = vec.z;
            in[i + 3] = vec.w;
          }
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            float b[N];
            const float *f = weights[slot][q] + (r * 3 + j) * Ns + c * N;
            if constexpr (N == 4) {
              float4 v = *reinterpret_cast<const float4 *>(f);
              b[0] = v.x;
              b[1] = v.y;
              b[2] = v.z;
              b[3] = v.w;
            } else {
#pragma unroll
              for (int z = 0; z < N; z++) b[z] = f[z];
            }
#pragma unroll
            for (int d = 0; d < N; ++d) {
#pragma unroll
              for (int i = 0; i < M; ++i) {
                if ((j == 0 && i % Size == 0) ||
                    (Stride == 1 && j == 2 && i % Size == Size - 1))
                  continue;
                int t = i * Stride + j - 1;
                acc[d][i] = __fmaf_rn(b[d], in[t], acc[d][i]);
              }
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int d = 0; d < N; ++d) {
    int channel = c0 + c * N + d;
    float *z = y + ((n + img) * co + channel) * Size * Size + (row + h0) * Size;
#pragma unroll
    for (int i = 0; i < M; i += 4)
      *reinterpret_cast<float4 *>(z + i) =
          make_float4(acc[d][i], acc[d][i + 1], acc[d][i + 2], acc[d][i + 3]);
  }
}

template <int Side, int K, int Threads, int Stride, int N = 4, int M = 16,
          int Ns = (N < 4 ? 32 : 64)>
void LaunchDirectConv(const float *x, const float *w, float *y, int n, int ci,
                      int co, cudaStream_t st) {
  constexpr int pixels = Threads * M * N / Ns;
  DirectConv3x3<Side, K, Threads, Stride, N, M, Ns>
      <<<dim3(n * Side * Side / pixels, co / Ns), Threads, 0, st>>>(x, w, y, ci,
                                                                    co);
}
bool DirectConv(const T &x, const T &w, const T &y, int n, int ci, int co,
                int side, int stride, cudaStream_t st) {
  // Whole tiles only. A block can span eight images at 4x4.
  if (n < 16 || n % 8 || ci % 4 || co % 64 || co / 32 > 65535 ||
      x->NumElements() > INT32_MAX || y->NumElements() > INT32_MAX ||
      w->NumElements() > INT32_MAX ||
      (reinterpret_cast<uintptr_t>(x->DataPtr()) & 15))
    return false;
  using Kernel = decltype(&LaunchDirectConv<4, 4, 128, 1>);
  Kernel kernel = nullptr;
  if (stride == 1) {
    switch (side) {
      case 4:
        if (n < 64 && ci % 8 == 0)
          kernel = &LaunchDirectConv<4, 8, 128, 1, 1>;
        else if (n < 128)
          kernel = &LaunchDirectConv<4, 4, 128, 1, 2>;
        else if (n >= 256 && co % 128 == 0)
          kernel = &LaunchDirectConv<4, 4, 256, 1, 4, 16, 128>;
        else if (ci % 8 == 0)
          kernel = &LaunchDirectConv<4, 8, 256, 1, 2, 16, 64>;
        else
          kernel = &LaunchDirectConv<4, 4, 128, 1>;
        break;
      case 8:
        if (n > 128)
          kernel = &LaunchDirectConv<8, 4, 256, 1, 2, 64, 64>;
        else if (n >= 64 && ci % 8 == 0)
          kernel = &LaunchDirectConv<8, 8, 128, 1, 1, 64, 32>;
        else
          kernel = &LaunchDirectConv<8, 4, 128, 1, 1, 64, 32>;
        break;
      case 16:
        kernel = n <= 64 ? &LaunchDirectConv<16, 4, 128, 1, 2, 32, 64>
                         : &LaunchDirectConv<16, 2, 128, 1>;
        break;
      case 32:
        kernel = &LaunchDirectConv<32, 2, 128, 1, 2, 32>;
        break;
    }
  } else if (stride == 2) {
    switch (side) {
      case 4:
        if (n < 64 && ci % 8 == 0)
          kernel = &LaunchDirectConv<4, 8, 64, 2, 1>;
        else if (n < 128)
          kernel = &LaunchDirectConv<4, 4, 128, 2, 2>;
        else
          kernel = &LaunchDirectConv<4, 4, 128, 2>;
        break;
      case 8:
        kernel = n < 128 ? &LaunchDirectConv<8, 4, 64, 2>
                         : &LaunchDirectConv<8, 2, 128, 2, 2, 64, 64>;
        break;
      case 16:
        kernel = n < 128 ? &LaunchDirectConv<16, 4, 128, 2>
                         : &LaunchDirectConv<16, 1, 256, 2>;
        break;
    }
  }
  if (!kernel) return false;
  // Only transpose the filter. No materialized im2col activation.
  Scratch packed(x, w->NumElements() * sizeof(float));
  LaunchNchwToNhwc(F(w), packed.fget(), 1, co, ci * 9, st);
  kernel(F(x), packed.fget(), F(y), n, ci, co, st);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

__global__ void SubsampleNchwToNhwcS2Kernel(const float *__restrict__ src,
                                            float *__restrict__ dst, int N,
                                            int C, int H, int W, int Oh,
                                            int Ow) {
  int64_t total = int64_t(N) * Oh * Ow * C;
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = static_cast<int>(idx % C);
  int64_t rem = idx / C;
  int ox = static_cast<int>(rem % Ow);
  rem /= Ow;
  int oy = static_cast<int>(rem % Oh);
  int n = static_cast<int>(rem / Oh);
  dst[idx] = src[((size_t(n) * C + c) * H + oy * 2) * W + ox * 2];
}

__global__ void ScatterNhwcToNchwS2Kernel(const float *__restrict__ src,
                                          float *__restrict__ dst, int N, int C,
                                          int H, int W, int Oh, int Ow) {
  int64_t total = int64_t(N) * C * H * W;
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int ix = static_cast<int>(idx % W);
  int64_t rem = idx / W;
  int iy = static_cast<int>(rem % H);
  rem /= H;
  int c = static_cast<int>(rem % C);
  int n = static_cast<int>(rem / C);
  int oy = iy >> 1, ox = ix >> 1;
  if (((iy | ix) & 1) == 0 && oy < Oh && ox < Ow) {
    dst[idx] = src[((size_t(n) * Oh + oy) * Ow + ox) * C + c];
  } else {
    dst[idx] = 0.f;
  }
}

template <int A, int B, int K, int RA = 4, int RB = 4, bool Down = false>
__global__ void PointGradPartial(const float *__restrict__ x,
                                 const float *__restrict__ g,
                                 float *__restrict__ part, int ci, int co,
                                 int area, int tiles) {
  constexpr int threads = A * B / (RA * RB);
  constexpr int pad = 4;
  int tid = threadIdx.x;
  int base_a = blockIdx.x * A, base_b = blockIdx.y * B;
  // Start with the last images visited by dX while their gradients
  // are still cached. The reduction reads the original split order.
  int split = gridDim.z - 1 - blockIdx.z;
  int begin = int64_t(split) * tiles / gridDim.z,
      end = int64_t(split + 1) * tiles / gridDim.z;
  __shared__ __align__(16) float sx[2][A][K + pad];
  __shared__ __align__(16) float sy[2][B][K + pad];
  auto prefetch = [&](int tile, int slot) {
    int k = tile * K;
    int sample = k >> (__ffs(area) - 1), offset = k & (area - 1);
#pragma unroll
    for (int i = tid; i < A * K / 4; i += threads) {
      int c = base_a + i * 4 / K, j = i * 4 % K;
      float *dst = sx[slot][i * 4 / K] + j;
      if constexpr (Down) {
        LoadEven4(dst, x, (sample * ci + c) * area + offset + j,
                  1 << ((__ffs(area) - 1) / 2));
      } else
        CopyTile4(dst,
                  x + ((sample * ci + (c < ci ? c : 0)) * area + offset + j),
                  c < ci);
    }
#pragma unroll
    for (int i = tid; i < B * K / 4; i += threads) {
      int c = base_b + i * 4 / K, j = i * 4 % K;
      CopyTile4(sy[slot][i * 4 / K] + j,
                g + ((sample * co + (c < co ? c : 0)) * area + offset + j),
                c < co);
    }
    CommitTile();
  };
  constexpr int cols = A / RA, rows = B / RB;
  int tx = tid % cols, ty = tid / cols;
  float acc[RB][RA] = {};
  prefetch(begin, begin % 2);
  for (int tile = begin; tile < end; ++tile) {
    int slot = tile % 2;
    WaitForTile();
    if (tile + 1 < end) prefetch(tile + 1, 1 - slot);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float a[RA], b[RB];
#pragma unroll
      for (int r = 0; r < RA; ++r) a[r] = sx[slot][tx + cols * r][k];
#pragma unroll
      for (int r = 0; r < RB; ++r) b[r] = sy[slot][ty + rows * r][k];
#pragma unroll
      for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int j = 0; j < RA; ++j) acc[r][j] = fmaf(a[j], b[r], acc[r][j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RB; ++r) {
    int b = base_b + ty + rows * r;
#pragma unroll
    for (int j = 0; j < RA; ++j) {
      int a = base_a + tx + cols * j;
      if (a < ci && b < co) part[(split * co + b) * ci + a] = acc[r][j];
    }
  }
}

template <int A, int B, int k = 16, int RA = 4, int RB = 4, bool Down = false>
void LaunchPointGrad(const T &x, const T &dy, const T &dw, int n, int ci,
                     int co, int area, cudaStream_t st) {
  int gx = DivUp(ci, A), gy = DivUp(co, B);
  // Keep the reduction boundaries of the 64x64 kernel when changing
  // the output tile to 96x96. Only the channel mapping should change.
  int groups = A == 96 && B == 96 ? DivUp(ci, 64) * DivUp(co, 64) : gx * gy;
  int split = std::max(
      1, std::min({n * area / 128, 1024 / groups, (1 << 23) / (ci * co)}));
  Scratch buf(x, split == 1 ? 0 : size_t(ci) * co * split * sizeof(float));
  PointGradPartial<A, B, k, RA, RB, Down>
      <<<dim3(gx, gy, split), A * B / (RA * RB), 0, st>>>(
          F(x), F(dy), split == 1 ? F(dw) : buf.fget(), ci, co, area,
          n * area / k);
  CUDA_CHECK(cudaGetLastError());
  if (split > 1) {
    ReduceSplits(buf.fget(), F(dw), ci * co, split, st);
  }
}

// One warp contracts a 32x32 plane. Each lane follows a column and
// retains the upstream gradient in a sliding three-row window.
__global__ void StemRows(const float *__restrict__ x,
                         const float *__restrict__ dy,
                         float *__restrict__ partial, int co) {
  constexpr int Channels = 2;
  int lane = threadIdx.x % 32;
  int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * Channels;
  int n = blockIdx.y;
  if (c >= co) return;
  x += n * 3 * 1024 + lane;
  dy += (n * co + c) * 1024 + lane;
  float dw[Channels][27] = {}, g[Channels][3] = {};
#pragma unroll
  for (int i = 0; i < Channels; ++i) g[i][1] = dy[i * 1024];
#pragma unroll 8
  for (int r = 0; r < 32; ++r) {
#pragma unroll
    for (int i = 0; i < Channels; ++i)
      g[i][0] = r < 31 ? dy[i * 1024 + (r + 1) * 32] : 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      float center = x[j * 1024 + r * 32];
      float a = __shfl_up_sync(0xffffffff, center, 1);
      float b = __shfl_down_sync(0xffffffff, center, 1);
      float p[] = {lane > 0 ? a : 0.f, center, lane < 31 ? b : 0.f};
#pragma unroll
      for (int i = 0; i < Channels; ++i) {
#pragma unroll
        for (int k = 0; k < 9; k++)
          dw[i][j * 9 + k] = fmaf(g[i][k / 3], p[k % 3], dw[i][j * 9 + k]);
      }
    }
#pragma unroll
    for (int i = 0; i < Channels; ++i) {
      g[i][2] = g[i][1];
      g[i][1] = g[i][0];
    }
  }
#pragma unroll
  for (int i = 0; i < Channels; ++i) {
#pragma unroll
    for (int k = 0; k < 27; ++k) {
      float a = dw[i][k];
#pragma unroll
      for (int d = 16; d; d >>= 1) a += __shfl_down_sync(0xffffffff, a, d);
      if (!lane) partial[(n * co + c + i) * 27 + k] = a;
    }
  }
}

// Four parity classes of dX use one, two, two and four taps respectively.
// Stage half of a 16x16 dY plane plus the lower row. Each thread updates
// two channels of a 2x16 patch. Every input pixel has a single writer.
__global__ void DownsampleInputGrad(const float *__restrict__ dy,
                                    const float *__restrict__ w,
                                    float *__restrict__ dx) {
  constexpr int K = 4, Ci = 64, Co = 128, Width = 16, Channels = 16, Rows = 9;
  __shared__ __align__(16) float act[2][K][Rows * Width],
      wt[2][K][Channels * 9];
  int id = threadIdx.x;
  int n = blockIdx.x / 2, y0 = (blockIdx.x % 2) * 8, c0 = blockIdx.y * Channels;
  int p = id / 8, c = id % 8, r = p / 2, q = p % 2 * 8;
  auto load = [&](int oc, int slot) {
#pragma unroll
    for (int i = id * 4; i < K * Channels * 9; i += 128 * 4) {
      int d = i / (Channels * 9), k = i % (Channels * 9);
      CopyTile4(wt[slot][d] + k, w + ((oc + d) * Ci + c0) * 9 + k);
    }
#pragma unroll
    for (int i = id * 4; i < K * Rows * Width; i += 128 * 4) {
      int d = i / (Rows * Width), off = i % (Rows * Width);
      int at = y0 * Width + off;
      bool valid = at < Width * Width;
      CopyTile4(act[slot][d] + off,
                dy + (n * Co + oc + d) * Width * Width + (valid ? at : 0),
                valid);
    }
    CommitTile();
  };
  float sum[2][2][16] = {};
  load(0, 0);
  for (int oc = 0; oc < Co; oc += K) {
    int buf = (oc / K) % 2;
    WaitForTile();
    if (oc + K < Co) load(oc + K, 1 - buf);
#pragma unroll
    for (int k = 0; k < K; k++) {
      float v[2][9];
#pragma unroll
      for (int y = 0; y < 2; y++) {
        auto *src = act[buf][k] + (r + y) * Width + q;
#pragma unroll
        for (int x = 0; x < 8; x += 4) {
          float4 vec = *reinterpret_cast<const float4 *>(src + x);
          v[y][x] = vec.x;
          v[y][x + 1] = vec.y;
          v[y][x + 2] = vec.z;
          v[y][x + 3] = vec.w;
        }
        v[y][8] = q == 0 ? src[8] : 0.f;
      }
#pragma unroll
      for (int j = 0; j < 9; j++) {
        int ky = j / 3, kx = j % 3, ry = (ky + 1) % 2, rx = (kx + 1) % 2;
#pragma unroll
        for (int d = 0; d < 2; d++) {
          float h = wt[buf][k][(c + d * 8) * 9 + j];
#pragma unroll
          for (int x = 0; x < 8; x++) {
            int i = x * 2 + rx;
            sum[d][ry][i] =
                __fmaf_rn(v[ky == 0][x + (kx == 0)], h, sum[d][ry][i]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int d = 0; d < 2; d++) {
    float *dst =
        dx + ((n * Ci + c0 + c + d * 8) * 32 + (y0 + r) * 2) * 32 + q * 2;
#pragma unroll
    for (int y = 0; y < 2; y++) {
#pragma unroll
      for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<float4 *>(dst + y * 32 + i) = make_float4(
            sum[d][y][i], sum[d][y][i + 1], sum[d][y][i + 2], sum[d][y][i + 3]);
    }
  }
}
// The 32 -> 16 transition would materialize 72 MiB of patches at
// batch 128. A block instead stages five input rows and two rows of dY
// for a tile of 8 x 64 channel pairs, computing all nine taps together.
__global__ void DownsampleFilterGrad(const float *__restrict__ x,
                                     const float *__restrict__ g,
                                     float *__restrict__ partial, int tiles) {
  constexpr int Size = 16, ci = 64, co = 128, A = 8, B = 64, RB = 4, Layers = 2;
  constexpr int T = A * B / RB, K = Size * Layers, W = Size * 2, P = W + 4,
                Rows = 2 * Layers + 1;
  __shared__ __align__(16) float sx[2][A][Rows][P], sy[2][B][K + 4];
  int id = threadIdx.x;
  int ca = blockIdx.x * A, cb = blockIdx.y * B;
  int start = tiles * blockIdx.z / gridDim.z,
      end = tiles * (blockIdx.z + 1) / gridDim.z;
  auto load = [&](int t, int slot) {
    int b = (t * Layers) / Size, r = (t * Layers) % Size;
#pragma unroll
    for (int i = id; i < A * Rows * W / 4; i += T) {
      int q = i * 4 / W, u = q / Rows, j = q % Rows, col = i * 4 % W,
          y = r * 2 + j - 1;
      CopyTile4(&sx[slot][u][j][col],
                x + ((b * ci + ca + u) * W + (y < 0 ? 0 : y)) * W + col,
                y >= 0);
    }
#pragma unroll
    for (int i = id; i < B * K / 4; i += T) {
      int c = i * 4 / K, col = i * 4 % K;
      CopyTile4(&sy[slot][c][col],
                g + ((b * co + cb + c) * Size + r) * Size + col);
    }
    CommitTile();
  };
  constexpr int H = B / RB;
  int tx = id % A, ty = id / A;
  float acc[RB][9] = {};
  load(start, 0);
  for (int t = start; t < end; t++) {
    int slot = (t - start) % 2;
    WaitForTile();
    if (t + 1 < end) load(t + 1, 1 - slot);
#pragma unroll
    for (int k = 0; k < K; k++) {
      int j = k % Size, row = k / Size * 2;
      float a[9], b[RB];
#pragma unroll
      for (int i = 0; i < 9; i++) {
        int ix = j * 2 + i % 3 - 1;
        a[i] = ix < 0 ? 0.f : sx[slot][tx][row + i / 3][ix];
      }
#pragma unroll
      for (int d = 0; d < RB; d++) b[d] = sy[slot][ty + H * d][k];
#pragma unroll
      for (int d = 0; d < RB; d++) {
#pragma unroll
        for (int i = 0; i < 9; i++) {
          if (j == 0 && i % 3 == 0) continue;
          acc[d][i] = __fmaf_rn(a[i], b[d], acc[d][i]);
        }
      }
    }
  }
#pragma unroll
  for (int d = 0; d < RB; d++) {
    int c = cb + ty + H * d;
#pragma unroll
    for (int i = 0; i < 9; i++)
      partial[((blockIdx.z * co + c) * ci + ca + tx) * 9 + i] = acc[d][i];
  }
}

// Transpose the spatial and channel axes while constructing the filter
// patches. Read 8 adjacent positions per channel and store in K=Ci*9 order.
__global__ void GatherStride2(const float *__restrict__ x,
                              float *__restrict__ col, int c, int oh, int ow) {
  __shared__ __align__(16) float buf[8][32 * 9 + 4];
  const int tid = threadIdx.x, ch = blockIdx.y * 32 + tid / 8;
  int pos = blockIdx.x * 8 + tid % 8;
  int area = oh * ow, r = pos / ow, q = pos % ow;
  int offset = (blockIdx.z * c + ch) * 4 * area + 4 * r * ow + 2 * q;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    float2 center = {0.f, 0.f};
    float left = 0.f;
    if (j > 0 || r > 0) {
      const float *p = x + offset + 2 * (j - 1) * ow;
      center = *reinterpret_cast<const float2 *>(p);
      if (q > 0) left = p[-1];
    }
    int k = (tid / 8) * 9 + j * 3;
    buf[tid % 8][k] = left;
    buf[tid % 8][k + 1] = center.x;
    buf[tid % 8][k + 2] = center.y;
  }
  __syncthreads();
  int base = (blockIdx.z * area + blockIdx.x * 8) * c * 9 + blockIdx.y * 288;
#pragma unroll
  for (int i = tid; i < 8 * 72; i += 256) {
    int pix = i / 72, k = (i % 72) * 4;
    *reinterpret_cast<float4 *>(col + base + pix * c * 9 + k) =
        *reinterpret_cast<float4 *>(buf[pix] + k);
  }
}

// Collect overlapping contributions in row-major filter order. Each
// thread writes a non-overlapping 2x2 block, without atomics.
__global__ void ScatterStride2(const float *__restrict__ src,
                               float *__restrict__ dst, int n, int c, int oh,
                               int ow) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int area = oh * ow, count = area * c * n;
  if (i >= count) return;
  int plane = i / area, pix = i % area;
  int b = plane / c, ch = plane % c, r = pix / ow, q = pix % ow;
  int anchor = plane * 4 * area + 4 * r * ow + q * 2;
  int pitch = n * area, col = ch * 9 * pitch + b * area + pix;
  float a = src[col + 4 * pitch];
  float b1 = q + 1 < ow ? src[col + 3 * pitch + 1] : 0.f;
  b1 += src[col + 5 * pitch];
  float a1 = r + 1 < oh ? src[col + pitch + ow] : 0.f;
  a1 += src[col + 7 * pitch];
  float d = (q + 1 < ow && r + 1 < oh) ? src[col + ow + 1] : 0.f;
  if (r + 1 < oh) d += src[col + 2 * pitch + ow];
  if (q + 1 < ow) d += src[col + 6 * pitch + 1];
  d += src[col + 8 * pitch];
  *reinterpret_cast<float2 *>(dst + anchor) = make_float2(a, b1);
  *reinterpret_cast<float2 *>(dst + anchor + 2 * ow) = make_float2(a1, d);
}

template <int S>
__global__ void Im2Col3x3FromNhwcKernel(const float *__restrict__ x_nhwc,
                                        float *__restrict__ col, int Ci, int H,
                                        int W, int Oh, int Ow) {
  __shared__ float tile[9][33];
  const int m = blockIdx.x;
  const int c0 = blockIdx.y * 32;
  const int ox = m % Ow;
  const int t = m / Ow;
  const int oy = t % Oh;
  const int n = t / Oh;
  const int iy0 = oy * S - 1;
  const int ix0 = ox * S - 1;

  const int tid = threadIdx.x;
  const int k9 = tid >> 5;
  const int lc = tid & 31;
  const int c = c0 + lc;
  float v = 0.f;
  if (c < Ci) {
    const int ky = k9 / 3;
    const int kx = k9 - ky * 3;
    const int iy = iy0 + ky;
    const int ix = ix0 + kx;
    if (static_cast<unsigned>(iy) < static_cast<unsigned>(H) &&
        static_cast<unsigned>(ix) < static_cast<unsigned>(W)) {
      v = x_nhwc[((size_t(n) * H + iy) * W + ix) * Ci + c];
    }
  }
  tile[k9][lc] = v;
  __syncthreads();

  const int K = Ci * 9;
  const int out_k = c0 * 9 + tid;
  if (out_k < K) {
    const int w_lc = tid / 9;
    const int w_k9 = tid - w_lc * 9;
    col[size_t(m) * K + out_k] = tile[w_k9][w_lc];
  }
}

template <int S>
__global__ void Col2Im3x3MKKernel(const float *__restrict__ col,
                                  float *__restrict__ dx, int Ci, int H, int W,
                                  int Oh, int Ow) {
  const int c = blockIdx.y;
  const int n = blockIdx.z;
  const int hw = H * W;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  const int iy = idx / W;
  const int ix = idx - iy * W;
  const int K = Ci * 9;
  const size_t n_base = size_t(n) * Oh * Ow;
  const int c9 = c * 9;
  float sum = 0.f;
  if constexpr (S == 1) {
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int oy = iy + 1 - ky;
      if (static_cast<unsigned>(oy) >= static_cast<unsigned>(Oh)) continue;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int ox = ix + 1 - kx;
        if (static_cast<unsigned>(ox) >= static_cast<unsigned>(Ow)) continue;
        size_t m = n_base + size_t(oy) * Ow + ox;
        sum += col[m * K + c9 + ky * 3 + kx];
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
        if (static_cast<unsigned>(ox) >= static_cast<unsigned>(Ow)) continue;
        size_t m = n_base + size_t(oy) * Ow + ox;
        sum += col[m * K + c9 + ky * 3 + kx];
      }
    }
  }
  dx[(size_t(n) * Ci + c) * hw + idx] = sum;
}

int ChooseIm2ColChunk(int N, int Oh, int Ow, int Ci) {
  constexpr int64_t kMaxColBytes = 80LL * 1024 * 1024;
  int64_t per_sample = int64_t(Oh) * Ow * Ci * 9 * sizeof(float);
  if (per_sample <= 0) return N;
  int max_n = static_cast<int>(std::max<int64_t>(1, kMaxColBytes / per_sample));
  if (max_n >= N) return N;
  int c = 1;
  while (c * 2 <= max_n) c *= 2;
  return std::min(N, c);
}

}  // namespace
}  // namespace infini_train::kernels::cuda
