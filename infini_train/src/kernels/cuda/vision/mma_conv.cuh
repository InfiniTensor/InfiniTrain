#pragma once

// NHWC Tensor Core convolutions for the first stages of CIFAR training.
// The 3x3 path covers 64-channel images at 32x32. The pointwise path covers
// the 16- and 24-channel MobileNetV2 bottlenecks with expansion factor six.

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "infini_train/src/kernels/cuda/vision/common.cuh"
#include "infini_train/src/kernels/cuda/vision/direct_conv.cuh"

namespace infini_train::kernels::cuda {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool Transpose>
__device__ __forceinline__ uint4 LoadFragment(unsigned addr) {
  uint4 a;
  if constexpr (Transpose)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(addr));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(addr));
  return a;
}

template <typename T16>
__device__ __forceinline__ void MmaTile(uint4 a, unsigned b0, unsigned b1,
                                        float4 &d) {
  if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  }
}
#endif

// F(2x2,3x3) in the two spatial dimensions. A filter line (a,b,c)
// maps to (a,(a+b+c)/2,(a-b+c)/2,c). Transpose channels and rotate
// the filter for the input gradient. Round once after both transforms.
template <typename T16, bool Backward>
__global__ void PackMmaFilter(const T16 *__restrict__ w,
                              T16 *__restrict__ out) {
  int ci = threadIdx.x, co = blockIdx.x;
  auto tap = [&](int t) {
    return float(
        w[Backward ? (ci * 9 + 8 - t) * 64 + co : (co * 9 + t) * 64 + ci]);
  };
  float v[4][3];
#pragma unroll
  for (int j = 0; j < 3; j++) {
    float a = tap(j), b = tap(j + 3), c = tap(j + 6);
    v[0][j] = a;
    v[1][j] = (a + b + c) * .5f;
    v[2][j] = (a - b + c) * .5f;
    v[3][j] = c;
  }
#pragma unroll
  for (int q = 0; q < 4; q++) {
    float a = v[q][0], b = v[q][1], c = v[q][2];
    // [output group, input group, vertical, horizontal, 16 outputs, 16 inputs]
    int t = (ci / 16) * 4 + q;
    int off = ((co / 16 * 16 + t) * 4 * 16 + co % 16) * 16 + ci % 16;
    out[off] = T16(a);
    out[off + 256] = T16((a + b + c) * .5f);
    out[off + 512] = T16((a - b + c) * .5f);
    out[off + 768] = T16(c);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <typename T16, bool Add = false, typename Fragment>
__device__ __forceinline__ Fragment CombineRows(Fragment a, Fragment b) {
  using Pair = typename Vec2Type<T16>::type;
  auto combine = [](unsigned x, unsigned y) {
    Pair u = *reinterpret_cast<Pair *>(&x), v = *reinterpret_cast<Pair *>(&y);
    Pair r = Add ? __hadd2(u, v) : __hsub2(u, v);
    return *reinterpret_cast<unsigned *>(&r);
  };
  if constexpr (std::is_same_v<Fragment, uint2>) {
    return make_uint2(combine(a.x, b.x), combine(a.y, b.y));
  } else {
    return make_uint4(combine(a.x, b.x), combine(a.y, b.y), combine(a.z, b.z),
                      combine(a.w, b.w));
  }
}

__device__ __forceinline__ uint2 LoadTransposedPair(unsigned addr) {
  uint2 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
               : "=r"(v.x), "=r"(v.y)
               : "r"(addr));
  return v;
}

#endif

// Each block covers eight rows and sixteen output channels. Each warp
// computes sixteen 2x2 tiles. Keep products and inverse transforms in FP32.
template <typename T16, bool Add = false>
__global__ void MmaConv3x3(const T16 *__restrict__ x,
                           const T16 *__restrict__ weight,
                           T16 *__restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int stages = 4;
  __shared__ __align__(128) uint4 data[320][8];
  __shared__ __align__(128) uint4 filters[stages][4][16][2];
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  int start = blockIdx.x / 4 * 256, y0 = start / 32 % 32;
  int group = blockIdx.x % 4;
  // Each warp owns 64 pixels and 16 output channels. Each lane
  // stores eight adjacent channels from four different pixels.
  auto address = [&](int i) {
    int pixel = start + warp * 64 + lane / 2 + 16 * i;
    return reinterpret_cast<uint4 *>(out + pixel * 64 + group * 16 +
                                     (lane % 2) * 8);
  };
  uint4 skip[4];
  if constexpr (Add) {
#pragma unroll
    for (int i = 0; i < 4; i++) skip[i] = *address(i);
  }
#pragma unroll
  for (int i = tid; i < 320 * 8; i += 128) {
    int row = i / 8, col = i % 8;
    bool valid = static_cast<unsigned>(y0 + row / 32 - 1) < 32;
    auto *src = x + (valid ? (start - 32 + row) * 64 + col * 8 : 0);
    CopyTile4(&data[row][col ^ ((row / 2) % 8)], src, valid);
  }
  // Each step consumes sixteen input channels at one vertical transform
  // index. Commit empty groups at the end to keep a fixed wait distance.
  auto prefetch = [&](int step) {
    if (step < 16) {
      int c = tid % 2, r = (tid / 2) % 16, q = tid / 32;
      auto *src = weight + ((group * 16 + step) * 128 + tid) * 8;
      CopyTile4(&filters[step % stages][q][r][c ^ ((r % 8) / 4)], src);
    }
    CommitTile();
  };
#pragma unroll
  for (int t = 0; t < stages - 1; t++) prefetch(t);
  auto advance = [&](int t) {
    asm volatile("cp.async.wait_group %0;" ::"n"(stages - 2) : "memory");
    __syncthreads();
    prefetch(t + stages - 1);
  };
  advance(0);
  float4 d[4][4][2] = {};
  int col = lane % 16 * 2 - 1;
  int row = warp * 64;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    uint4 v[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint4 line[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int r = row + i * 32 + max(0, min(col + j, 31));
        uint4 u = LoadFragment<false>(__cvta_generic_to_shared(
            &data[r][(k * 2 + lane / 16) ^ ((r / 2) % 8)]));
        // The left and right edge pixels belong to the first and last
        // four lanes, respectively, after ldmatrix distributes the tile.
        if (j == 0 && lane < 4) {
          u.x = 0;
          u.z = 0;
        }
        if (j == 3 && lane >= 28) {
          u.y = 0;
          u.w = 0;
        }
        line[i] = u;
      }
      v[0][j] = CombineRows<T16>(line[0], line[2]);
      v[1][j] = CombineRows<T16, true>(line[1], line[2]);
      v[2][j] = CombineRows<T16>(line[2], line[1]);
      v[3][j] = CombineRows<T16>(line[1], line[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      auto &u = v[i];
      uint4 a[4] = {CombineRows<T16>(u[0], u[2]),
                    CombineRows<T16, true>(u[1], u[2]),
                    CombineRows<T16>(u[2], u[1]), CombineRows<T16>(u[1], u[3])};
      int t = k * 4 + i;
      if (t > 0) advance(t);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        int r = lane % 16;
        uint4 f = LoadFragment<false>(__cvta_generic_to_shared(
            &filters[t % stages][q][r][(lane / 16) ^ ((r % 8) / 4)]));
        MmaTile<T16>(a[q], f.x, f.z, d[i][q][0]);
        MmaTile<T16>(a[q], f.y, f.w, d[i][q][1]);
      }
    }
  }
  // All warps have finished reading the activation tile. Reuse it
  // to gather four pairs into one aligned write. XOR the lane group
  // with column parity and channel half to keep the banks distinct.
  __syncthreads();
  using V = Vec2Type<T16>;
  auto *tile = reinterpret_cast<typename V::type *>(data) + warp * 512;
  auto put = [&](int row, int half, float a, float b) {
    int k = row * 2 + half;
    tile[k * 32 + (lane ^ ((k % 4) * 4))] = V::FromFloat2(make_float2(a, b));
  };
  auto invert = [](float4 a, float4 b, float4 c, float4 e, float4 &first,
                   float4 &second) {
    first = make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z,
                        a.w + b.w + c.w);
    second = make_float4(b.x - c.x - e.x, b.y - c.y - e.y, b.z - c.z - e.z,
                         b.w - c.w - e.w);
  };
#pragma unroll
  for (int i = 0; i < 2; i++) {
    float4 a[4][2];
#pragma unroll
    for (int j = 0; j < 4; j++)
      invert(d[j][0][i], d[j][1][i], d[j][2][i], d[j][3][i], a[j][0], a[j][1]);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float4 b, c;
      invert(a[0][j], a[1][j], a[2][j], a[3][j], b, c);
      put(j, i, b.x, b.y);
      put(j + 2, i, b.z, b.w);
      put(j + 4, i, c.x, c.y);
      put(j + 6, i, c.z, c.w);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int group4 = lane % 4;
    int base = (i * 4 + group4) * 32 + ((lane / 4) ^ group4) * 4;
    uint4 v = *reinterpret_cast<uint4 *>(tile + base);
    if constexpr (Add) v = CombineRows<T16, true>(skip[i], v);
    *address(i) = v;
  }
#endif
}

// dW = G^T [(A dY A^T) (B^T x B)] G, one transform coefficient at
// a time. Each warp computes sixteen filters against eight input channels.
// Fold the minus sign of the fourth A row into the projection instead
// of negating a low-precision input. Apply both G^T maps in FP32.
template <typename T16>
__global__ void MmaFilterGrad(const T16 *__restrict__ x,
                              const T16 *__restrict__ dy,
                              float *__restrict__ part, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(128) uint4 data[2][129][8];
  __shared__ __align__(128) uint4 delta[2][64][2];
  int id = threadIdx.x, lane = id % 32;
  int oc = blockIdx.y * 16, ic = id / 32 * 8;
  int first = n * 16 * blockIdx.x / gridDim.x,
      last = n * 16 * (blockIdx.x + 1) / gridDim.x;
  auto load = [&](int tile, int slot) {
    int start = tile * 64, y0 = tile * 2 % 32;
#pragma unroll
    for (int i = id; i < 129 * 8; i += 256) {
      int row = i / 8, col = i % 8;
      bool valid = row < 128 && static_cast<unsigned>(y0 + row / 32 - 1) < 32;
      auto *src = x + (valid ? (start - 32 + row) * 64 + col * 8 : 0);
      CopyTile4(&data[slot][row][col ^ (row / 2 % 8)], src, valid);
    }
    if (id < 128) {
      int row = id / 2, col = id % 2;
      CopyTile4(&delta[slot][row][col ^ ((row / 2 % 8) / 4)],
                dy + (start + row) * 64 + oc + col * 8);
    }
    CommitTile();
  };
  float4 d[4][4] = {};
  load(first, 0);
  for (int tile = first; tile < last; ++tile) {
    int slot = (tile - first) % 2;
    WaitForTile();
    if (tile + 1 < last) load(tile + 1, 1 - slot);
    int p = lane % 16 * 2;
    int r = (lane % 8 + (lane / 16) * 8) * 2;
    int c = (lane / 8) % 2;
    auto get = [&](int i) {
      return LoadFragment<true>(
          __cvta_generic_to_shared(&delta[slot][i][c ^ ((i / 2 % 8) / 4)]));
    };
    auto even = get(r), odd = get(r + 1), low = get(r + 32),
         corner = get(r + 33);
    uint4 g0[4] = {even, CombineRows<T16, true>(even, odd),
                   CombineRows<T16>(even, odd), odd};
    uint4 g1[4] = {low, CombineRows<T16, true>(low, corner),
                   CombineRows<T16>(low, corner), corner};
    uint2 u[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int col = p + j - 1;
      uint2 v[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        int row = static_cast<unsigned>(col) < 32 ? col + q * 32 : 128;
        v[q] = LoadTransposedPair(__cvta_generic_to_shared(
            &data[slot][row][(ic / 8) ^ (row / 2 % 8)]));
      }
      u[0][j] = CombineRows<T16>(v[0], v[2]);
      u[1][j] = CombineRows<T16, true>(v[1], v[2]);
      u[2][j] = CombineRows<T16>(v[2], v[1]);
      u[3][j] = CombineRows<T16>(v[1], v[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      auto &v = u[i];
      uint2 data_row[4] = {
          CombineRows<T16>(v[0], v[2]), CombineRows<T16, true>(v[1], v[2]),
          CombineRows<T16>(v[2], v[1]), CombineRows<T16>(v[1], v[3])};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        auto a = g0[j], b = g1[j];
        uint4 grad = i == 0   ? a
                     : i == 1 ? CombineRows<T16, true>(a, b)
                     : i == 2 ? CombineRows<T16>(a, b)
                              : b;
        MmaTile<T16>(grad, data_row[j].x, data_row[j].y, d[i][j]);
      }
    }
  }
  int row = (blockIdx.x * 64 + oc + lane / 4) * 9 * 64,
      col = ic + 2 * (lane % 4);
  auto project = [](float a, float b, float c, float e) {
    float even = (b + c) * .5f;
    return make_float3(a + even, (b - c) * .5f, even - e);
  };
#pragma unroll
  for (int l = 0; l < 2; l++) {
    float result[3][3][2];
#pragma unroll
    for (int q = 0; q < 2; q++) {
      float t[4][3];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto take = [&](float4 a) {
          return l == 0 ? (q == 0 ? a.x : a.y) : (q == 0 ? a.z : a.w);
        };
        float3 v =
            project(take(d[i][0]), take(d[i][1]), take(d[i][2]), take(d[i][3]));
        t[i][0] = v.x;
        t[i][1] = v.y;
        t[i][2] = v.z;
      }
#pragma unroll
      for (int i = 0; i < 3; i++) {
        float3 v = project(t[0][i], t[1][i], t[2][i], t[3][i]);
        result[0][i][q] = v.x;
        result[1][i][q] = v.y;
        result[2][i][q] = v.z;
      }
    }
#pragma unroll
    for (int i = 0; i < 9; i++) {
      auto *ptr = reinterpret_cast<float2 *>(part + row + l * 8 * 9 * 64 + col +
                                             i * 64);
      ptr[0] = make_float2(result[i / 3][i % 3][0], result[i / 3][i % 3][1]);
    }
  }
#endif
}

void LaunchMmaFilterGrad(const T &x, const T &dy, const T &dw, int n,
                         cudaStream_t st) {
  // Four CTAs per split. Limit workspace to less than 12 MiB.
  const int splits = n < 192 ? 42 : 85;
  constexpr int weights = 64 * 64 * 9;
  Scratch tmp(x, size_t(splits) * weights * sizeof(float));
  auto launch = [&](const auto *src) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
    MmaFilterGrad<<<dim3(splits, 4), 256, 0, st>>>(
        src, static_cast<const T16 *>(dy->DataPtr()), tmp.fget(), n);
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
  else
    launch(static_cast<const __half *>(x->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  ReduceGradGrid<32, 8, 64>
      <<<weights / 32, 256, 0, st>>>(tmp.fget(), F(dw), weights, splits);
  CUDA_CHECK(cudaGetLastError());
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned TransposeFragment(unsigned r) {
  unsigned v;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(r));
  return v;
}
#endif

// A warp produces 32 pixels x 48 channels. The narrow reduction fits
// entirely in registers. For dX transpose the projection fragments in
// registers. A shared tile coalesces the six 8-channel output fragments.
template <typename T16, int K, bool Backward>
__global__ void MmaPointwise(const T16 *__restrict__ in,
                             const T16 *__restrict__ w, T16 *__restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int Warps = K == 24 ? 8 : 4;
  constexpr int N = K * 6, Groups = N / 48;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int r0 = (blockIdx.x / Groups * Warps + warp) * 32;
  int c0 = blockIdx.x % Groups * 48;
  int row = lane / 4, col = (lane % 4) * 2;
  auto pair = [](const T16 *p) {
    return *reinterpret_cast<const unsigned *>(p);
  };
  float4 d[2][6] = {};
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    uint4 a[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const T16 *p = in + (r0 + r * 16 + row) * K + k + col;
      a[r] = make_uint4(pair(p), pair(p + 8 * K), k + 8 < K ? pair(p + 8) : 0,
                        k + 8 < K ? pair(p + 8 * K + 8) : 0);
    }
#pragma unroll
    for (int s = 0; s < 6; s++) {
      unsigned b0, b1;
      if constexpr (Backward) {
        const T16 *p = w + (k + row) * N + c0 + s * 8 + col;
        b0 = TransposeFragment(pair(p));
        b1 = k + 8 < K ? TransposeFragment(pair(p + 8 * N)) : 0;
      } else {
        const T16 *p = w + (c0 + s * 8 + row) * K + k + col;
        b0 = pair(p);
        b1 = k + 8 < K ? pair(p + 8) : 0;
      }
#pragma unroll
      for (int r = 0; r < 2; r++) MmaTile<T16>(a[r], b0, b1, d[r][s]);
    }
  }
  auto pack = [](float x, float y) {
    auto v = Vec2Type<T16>::FromFloat2(make_float2(x, y));
    return *reinterpret_cast<const unsigned *>(&v);
  };
  __shared__ __align__(16) unsigned sm[Warps][32][24];
#pragma unroll
  for (int r = 0; r < 2; r++) {
#pragma unroll
    for (int s = 0; s < 6; s++) {
      auto v = d[r][s];
      int x = s * 4 + lane % 4;
      sm[warp][r * 16 + row][x] = pack(v.x, v.y);
      sm[warp][r * 16 + row + 8][x] = pack(v.z, v.w);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = lane; i < 32 * 6; i += 32) {
    auto *src = sm[warp][i / 6] + (i % 6) * 4;
    *reinterpret_cast<uint4 *>(out + ((r0 + i / 6) * N + c0 + i % 6 * 8)) =
        *reinterpret_cast<const uint4 *>(src);
  }
#endif
}
bool SupportsMma(const T &x) {
  // Require both the tuned GPU architecture and a binary compiled with
  // the Ampere or newer instruction set (including PTX compiled by the driver).
  thread_local int cached_device = -1;
  thread_local bool supported = false;
  if (cached_device != x->GetDevice().index()) {
    cudaFuncAttributes attrs{};
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, MmaConv3x3<__half>));
    supported = attrs.binaryVersion >= 120 && attrs.ptxVersion >= 80;
    cached_device = x->GetDevice().index();
  }
  return supported;
}

template <typename Launch>
void DispatchPointwise(const T &x, int k, const Launch &launch) {
  auto dispatch = [&](auto depth) {
    if (x->Dtype() == DataType::kBFLOAT16)
      launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()), depth);
    else
      launch(static_cast<const __half *>(x->DataPtr()), depth);
  };
  if (k == 16)
    dispatch(std::integral_constant<int, 16>{});
  else
    dispatch(std::integral_constant<int, 24>{});
  CUDA_CHECK(cudaGetLastError());
}

template <bool Backward>
bool TryMmaPointwise(const T &x, const T &w, const T &out, int m, int k, int n,
                     cudaStream_t st) {
  if ((k != 16 && k != 24) || n != k * 6 || m < 2048 || m % 256 ||
      m > INT32_MAX / n || (reinterpret_cast<uintptr_t>(x->DataPtr()) & 3) ||
      (reinterpret_cast<uintptr_t>(w->DataPtr()) & 3) || !SupportsMma(x))
    return false;
  auto launch = [&](const auto *src, auto depth) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
    constexpr int K = decltype(depth)::value, threads = K == 24 ? 256 : 128;
    MmaPointwise<T16, K, Backward><<<m / threads *(K / 8), threads, 0, st>>>(
        src, static_cast<const T16 *>(w->DataPtr()),
        static_cast<T16 *>(out->DataPtr()));
  };
  DispatchPointwise(x, k, launch);
  return true;
}

// For both expansion and projection, contract the same pair of row-major
// matrices [pixels, 6K] and [pixels, K]. A block owns every weight for a
// disjoint group of pixels, so each activation is loaded once. A fixed
// second reduction avoids atomics and transposes projection gradients.
template <typename T16, int K>
__global__ void MmaPointGrad(const T16 *__restrict__ narrow,
                             const T16 *__restrict__ wide,
                             float *__restrict__ part, int pixels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int N = K * 6, Tile = 32, threads = N * 2;
  __shared__ __align__(128) uint4 a[2][Tile][N / 8], b[2][Tile][K / 8];
  const int id = threadIdx.x, lane = id % 32, warp = id / 32;
  int first = (pixels / Tile) * blockIdx.x / gridDim.x,
      last = (pixels / Tile) * (blockIdx.x + 1) / gridDim.x;
  auto load = [&](int t, int slot) {
#pragma unroll
    for (int j = id; j < Tile * N / 8; j += threads)
      CopyTile4(&a[slot][j / (N / 8)][j % (N / 8)],
                wide + t * Tile * N + j * 8);
    if (id < Tile * K / 8)
      CopyTile4(&b[slot][id / (K / 8)][id % (K / 8)],
                narrow + t * Tile * K + id * 8);
    CommitTile();
  };
  float4 d[K / 8] = {};
  load(first, 0);
  for (int t = first; t < last; t++) {
    int slot = (t - first) % 2;
    WaitForTile();
    if (t + 1 < last) load(t + 1, 1 - slot);
#pragma unroll
    for (int i = 0; i < Tile; i += 16) {
      int row = i + lane % 8 + (lane / 16) * 8;
      int col = warp * 2 + (lane / 8) % 2;
      auto f = LoadFragment<true>(__cvta_generic_to_shared(&a[slot][row][col]));
#pragma unroll
      for (int j = 0; j < K / 8; j++) {
        unsigned addr = __cvta_generic_to_shared(&b[slot][i + lane % 16][j]),
                 b0, b1;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
            : "=r"(b0), "=r"(b1)
            : "r"(addr));
        MmaTile<T16>(f, b0, b1, d[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < K / 8; j++) {
    int row = warp * 16 + lane / 4, col = j * 8 + (lane % 4) * 2;
    float *dst = part + (blockIdx.x * N + row) * K + col;
    float4 v = d[j];
    *reinterpret_cast<float2 *>(dst) = make_float2(v.x, v.y);
    *reinterpret_cast<float2 *>(dst + 8 * K) = make_float2(v.z, v.w);
  }
#endif
}

bool TryMmaPointGrad(const void *x, const T &dy, const T &dw, int m, int ci,
                     int co, cudaStream_t st) {
  bool transpose = ci > co;
  int k = transpose ? co : ci, n = transpose ? ci : co;
  if ((k != 16 && k != 24) || n != 6 * k || m < 8192 || m % 32 ||
      m > INT32_MAX / n || (reinterpret_cast<uintptr_t>(x) & 15) ||
      (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) || !SupportsMma(dy))
    return false;
  const int splits = m / 32 < 320 ? m / 32 : 320;
  Scratch part(dy, size_t(splits) * n * k * sizeof(float));
  auto launch = [&](const auto *grad, auto depth) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(grad)>>;
    constexpr int K = decltype(depth)::value, N = K * 6;
    auto *src = static_cast<const T16 *>(x);
    MmaPointGrad<T16, K><<<splits, N * 2, 0, st>>>(
        transpose ? grad : src, transpose ? src : grad, part.fget(), m);
    CUDA_CHECK(cudaGetLastError());
    if (transpose)
      ReduceGradGrid<16, 16, K, N>
          <<<N * K / 16, 256, 0, st>>>(part.fget(), F(dw), N * K, splits);
    else
      ReduceGradGrid<16, 16>
          <<<N * K / 16, 256, 0, st>>>(part.fget(), F(dw), N * K, splits);
  };
  DispatchPointwise(dy, k, launch);
  return true;
}

bool UseMmaConv(const T &x, const T &w, int stride, int pad, int groups) {
  const auto &s = x->Dims();
  const auto &f = w->Dims();
  if (!x->is_nhwc() || !w->is_nhwc() || stride != 1 || pad != 1 ||
      groups != 1 || s[2] != 32 || s[3] != 32 || s[1] != 64 || f[0] != 64 ||
      f[2] != 3 || f[3] != 3 || s[0] < 32 || s[0] > 256 ||
      (reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) ||
      (reinterpret_cast<uintptr_t>(w->DataPtr()) & 15))
    return false;
  return SupportsMma(x);
}

template <bool Backward, bool Add = false>
void LaunchMmaConv(const T &x, const T &w, const T &out, int n,
                   cudaStream_t st) {
  auto launch = [&](const auto *src) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
    Scratch packed(w, 16 * 64 * 64 * sizeof(T16));
    auto *filter = static_cast<T16 *>(packed.get());
    PackMmaFilter<T16, Backward>
        <<<64, 64, 0, st>>>(static_cast<const T16 *>(w->DataPtr()), filter);
    CUDA_CHECK(cudaGetLastError());
    MmaConv3x3<T16, Add><<<n * 16, 128, 0, st>>>(
        src, filter, static_cast<T16 *>(out->DataPtr()));
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
  else
    launch(static_cast<const __half *>(x->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace
}  // namespace infini_train::kernels::cuda
