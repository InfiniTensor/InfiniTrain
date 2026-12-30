#pragma once

// F(4x4, 3x3) transforms and matrix products for small feature maps.

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <type_traits>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "infini_train/src/kernels/cuda/vision/common.cuh"
#include "infini_train/src/kernels/cuda/vision/direct_conv.cuh"
#include "infini_train/src/kernels/cuda/vision/mma_conv.cuh"
#include "infini_train/src/kernels/cuda/vision/tuning.cuh"

#include <cublasLt.h>

namespace infini_train::kernels::cuda {
namespace {

// cuBLASLt's first heuristic can be far from optimal for narrow channels
// or long K. Each eager tuning trial overwrites the entire destination.
// With beta=1 the residual is a separate, read-only input, so repetitions
// cannot accumulate into a previous trial. Never tune inside capture.
struct AmpProduct {
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t lhs{}, rhs{}, out{};
  cublasLtMatmulAlgo_t algorithm{};
  size_t workspace{};
  bool valid = false;
  AmpProduct() = default;
  AmpProduct(const AmpProduct &) = delete;
  AmpProduct &operator=(const AmpProduct &) = delete;
  ~AmpProduct() {
    if (lhs) cublasLtMatrixLayoutDestroy(lhs);
    if (rhs) cublasLtMatrixLayoutDestroy(rhs);
    if (out) cublasLtMatrixLayoutDestroy(out);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};
using AmpKey = std::array<int, 9>;
struct AmpProducts {
  cublasLtHandle_t handle{};
  std::map<AmpKey, AmpProduct> cache;
  AmpProducts() { CUBLAS_CHECK(cublasLtCreate(&handle)); }
  ~AmpProducts() {
    cache.clear();
    cublasLtDestroy(handle);
  }
  AmpProducts(const AmpProducts &) = delete;
  AmpProducts &operator=(const AmpProducts &) = delete;
};

void MultiplyAmp(const T &x, cudaStream_t st, cublasOperation_t ta,
                 cublasOperation_t tb, int m, int n, int k, const void *a,
                 const void *b, void *c, cudaDataType_t dtype,
                 cudaDataType_t output, int batches = 1,
                 const void *residual = nullptr) {
  thread_local std::map<int, AmpProducts> devices;
  auto &ctx = devices[x->GetDevice().index()];
  int lda = ta == CUBLAS_OP_N ? m : k, ldb = tb == CUBLAS_OP_N ? k : n;
  if (residual) {
    CHECK(batches == 1 && c != residual &&
          (output == CUDA_R_16F || output == CUDA_R_16BF));
  }
  const auto *beta = residual ? &kOne : &kZero;
  auto fallback = [&]() {
    // Classic cuBLAS reads C from the destination itself.
    if (residual)
      CUDA_CHECK(cudaMemcpyAsync(c, residual, size_t(m) * n * sizeof(uint16_t),
                                 cudaMemcpyDeviceToDevice, st));
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        GetBlas(x), ta, tb, m, n, k, &kOne, a, dtype, lda, int64_t(m) * k, b,
        dtype, ldb, int64_t(k) * n, beta, c, output, m, int64_t(m) * n, batches,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  };
  if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
       reinterpret_cast<uintptr_t>(c)) &
          15 ||
      (m | n | k) & 7) {
    fallback();
    return;
  }
  AmpKey key = {m, n, k, ta, tb, dtype, output, batches, residual != nullptr};
  auto it = ctx.cache.find(key);
  auto execute = [&](const AmpProduct &plan, const cublasLtMatmulAlgo_t &algo,
                     void *ws, size_t bytes) {
    return cublasLtMatmul(ctx.handle, plan.op, &kOne, a, plan.lhs, b, plan.rhs,
                          beta, residual ? residual : c, plan.out, c, plan.out,
                          &algo, ws, bytes, st);
  };
  if (it == ctx.cache.end()) {
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(st, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      fallback();
      return;
    }
    it = ctx.cache.try_emplace(key).first;
    auto &plan = it->second;
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    auto layout = [&](cublasLtMatrixLayout_t &l, cudaDataType_t dt, int rows,
                      int cols) {
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&l, dt, rows, cols, rows));
      if (batches > 1) {
        int64_t stride = int64_t(rows) * cols;
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches)));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
            sizeof(stride)));
      }
    };
    layout(plan.lhs, dtype, lda, ta == CUBLAS_OP_N ? k : m);
    layout(plan.rhs, dtype, ldb, tb == CUBLAS_OP_N ? n : k);
    layout(plan.out, output, m, n);
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    constexpr size_t limit = 32u << 20;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)));
    constexpr int count = 8;
    cublasLtMatmulHeuristicResult_t results[count];
    int got = 0;
    auto rc = cublasLtMatmulAlgoGetHeuristic(ctx.handle, plan.op, plan.lhs,
                                             plan.rhs, plan.out, plan.out, pref,
                                             count, results, &got);
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    if (rc == CUBLAS_STATUS_SUCCESS && got > 0) {
      auto &pick = VisionTuning(x->GetDevice().index())[{
          0, m, n, k, ta, tb, dtype, output, batches, residual != nullptr}];
      if (pick.rank >= 0 && pick.rank < got) {
        const auto &candidate = results[pick.rank];
        if (candidate.state == CUBLAS_STATUS_SUCCESS &&
            candidate.workspaceSize == size_t(pick.workspace)) {
          plan.algorithm = candidate.algo;
          plan.workspace = candidate.workspaceSize;
          Scratch work(x, plan.workspace);
          if (execute(plan, plan.algorithm, work.get(), plan.workspace) ==
              CUBLAS_STATUS_SUCCESS) {
            plan.valid = true;
            return;
          }
        }
        pick = {};
      }
      size_t bytes = 0;
      for (int i = 0; i < got; ++i)
        if (results[i].state == CUBLAS_STATUS_SUCCESS)
          bytes = std::max(bytes, results[i].workspaceSize);
      Scratch work(x, bytes);
      cudaEvent_t start, end;
      CUDA_CHECK(cudaEventCreate(&start));
      CUDA_CHECK(cudaEventCreate(&end));
      float best = 1.e30f;
      for (int i = 0; i < got; ++i) {
        auto &candidate = results[i];
        if (candidate.state != CUBLAS_STATUS_SUCCESS) continue;
        auto run = [&]() {
          return execute(plan, candidate.algo, work.get(),
                         candidate.workspaceSize);
        };
        if (run() != CUBLAS_STATUS_SUCCESS) continue;
        CUDA_CHECK(cudaEventRecord(start, st));
        for (int rep = 0; rep < 8; ++rep) CUBLAS_CHECK(run());
        CUDA_CHECK(cudaEventRecord(end, st));
        CUDA_CHECK(cudaEventSynchronize(end));
        float time;
        CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
        if (time < best) {
          best = time;
          pick = {i, int64_t(candidate.workspaceSize), false};
          plan.algorithm = candidate.algo;
          plan.workspace = candidate.workspaceSize;
          plan.valid = true;
        }
      }
      CUDA_CHECK(cudaEventDestroy(start));
      CUDA_CHECK(cudaEventDestroy(end));
    }
  }
  auto &plan = it->second;
  if (!plan.valid) {
    fallback();
    return;
  }
  Scratch work(x, plan.workspace);
  CUBLAS_CHECK(execute(plan, plan.algorithm, work.get(), plan.workspace));
}

template <bool Delta>
__device__ __forceinline__ void Transform6(const float *x, float *y) {
  if constexpr (Delta) {
    float a = x[0] + x[2], b = x[1] + x[3];
    float c = x[0] + 4.f * x[2], d = 2.f * x[1] + 8.f * x[3];
    y[0] = x[0];
    y[1] = a + b;
    y[2] = a - b;
    y[3] = c + d;
    y[4] = c - d;
    y[5] = x[3];
  } else {
    float a = x[4] - 4.f * x[2], b = x[3] - 4.f * x[1];
    float c = x[4] - x[2], d = 2.f * (x[3] - x[1]);
    y[0] = 4.f * x[0] - 5.f * x[2] + x[4];
    y[1] = a + b;
    y[2] = a - b;
    y[3] = c + d;
    y[4] = c - d;
    y[5] = 4.f * x[1] - 5.f * x[3] + x[5];
  }
}

template <bool Filter>
__device__ __forceinline__ void F4Transform(const float *a, float *b) {
  if constexpr (Filter) {
    float u = a[0] + a[2], v = a[0] + 4.f * a[2];
    // Scale each filter axis by three. All transform coefficients then
    // have exact binary representations. Undo the factor of nine after
    // the FP32 inverse transform, before rounding the output.
    b[0] = a[0] * .75f;
    b[1] = (u + a[1]) * (-.5f);
    b[2] = (u - a[1]) * (-.5f);
    b[3] = (v + 2.f * a[1]) * .125f;
    b[4] = (v - 2.f * a[1]) * .125f;
    b[5] = a[2] * 3.f;
  } else
    Transform6<false>(a, b);
}
template <typename T16, bool Filter, bool Rotate = false, bool Delta = false>
__global__ void F4Tile(const T16 *__restrict__ x, T16 *__restrict__ out,
                       int count, int c, int side) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr int width = Filter ? 3 : (Delta ? 4 : 6);
  int tile = i / c, ch = i - tile * c;
  int per_row = side / 4;
  int y0 = (tile / per_row) * 4;
  int top = y0 - 1, left = (tile % per_row) * 4 - 1;
  float rows[width][6];
#pragma unroll
  for (int r = 0; r < width; ++r) {
    float row[width] = {};
#pragma unroll
    for (int k = 0; k < width; ++k) {
      if constexpr (Filter) {
        int p = Rotate ? 8 - (3 * r + k) : 3 * r + k;
        row[k] = CastElem<float>(x[(tile * 9 + p) * c + ch]);
      } else if constexpr (Delta) {
        row[k] = CastElem<float>(x[((y0 + r) * side + left + 1 + k) * c + ch]);
      } else if ((static_cast<unsigned>(y0 % side + r - 1) <
                      static_cast<unsigned>(side) &&
                  static_cast<unsigned>(left + k) <
                      static_cast<unsigned>(side))) {
        row[k] = CastElem<float>(x[((top + r) * side + left + k) * c + ch]);
      }
    }
    if constexpr (Delta)
      Transform6<true>(row, rows[r]);
    else
      F4Transform<Filter>(row, rows[r]);
  }
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    float v[width], t[6];
#pragma unroll
    for (int k = 0; k < width; ++k) v[k] = rows[k][j];
    if constexpr (Delta)
      Transform6<true>(v, t);
    else
      F4Transform<Filter>(v, t);
#pragma unroll
    for (int k = 0; k < 6; ++k)
      out[(k * 6 + j) * count + i] = CastElem<T16>(t[k]);
  }
}

__device__ __forceinline__ void F4Inverse(const float *a, float *b) {
  float ab = a[1] + a[2], cd = a[3] + a[4], u = a[1] - a[2], v = a[3] - a[4];
  b[0] = (a[0] + ab) + cd;
  b[1] = u + 2.f * v;
  b[2] = ab + 4.f * cd;
  b[3] = (u + 8.f * v) + a[5];
}
template <typename T16, bool Add>
__global__ void F4Output(const float *__restrict__ product, T16 *__restrict__ y,
                         int count, int c, int side) {
  constexpr int extent = 4;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int tile = i / c;
  int p = (tile / (side / 4) * side + tile % (side / 4)) * 4;
  T16 skip[extent][extent];
  if constexpr (Add) {
#pragma unroll
    for (int k = 0; k < extent; k++)
#pragma unroll
      for (int r = 0; r < extent; r++)
        skip[k][r] = y[(p + r * side + k) * c + i % c];
  }
  float rows[6][extent];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) v[k] = product[(r * 6 + k) * count + i];
    F4Inverse(v, rows[r]);
  }
#pragma unroll
  for (int k = 0; k < extent; ++k) {
    float v[6], o[extent];
#pragma unroll
    for (int r = 0; r < 6; ++r) v[r] = rows[r][k];
    F4Inverse(v, o);
#pragma unroll
    for (int r = 0; r < extent; ++r) {
      int off = (p + r * side + k) * c + i % c;
      T16 grad = CastElem<T16>(o[r] * (1.f / 9.f));
      if constexpr (Add) grad = __hadd(skip[k][r], grad);
      y[off] = grad;
    }
  }
}

// At larger resolutions, traffic to store and reload the tiles outweighs
// the GEMM savings. The filter gradient has a different crossover point.
bool UseF4(const T &x, const T &w, int stride, int pad, int groups) {
  const auto &a = x->Dims();
  const auto &b = w->Dims();
  return x->is_nhwc() && w->is_nhwc() && groups == 1 && stride == 1 &&
         pad == 1 && b[2] == 3 && b[3] == 3 && b[0] == a[1] && a[1] % 64 == 0 &&
         a[1] <= 512 && a[0] >= 32 && a[0] <= 256 && a[0] % 16 == 0 &&
         a[2] == a[3] && (a[2] == 4 || a[2] == 8 || a[2] == 16);
}

// Each 4x4 output patch contributes one Winograd tile. Treat each of the
// 36 coordinates as a matrix product, keeping K contiguous in the forward
// pass. dX transposes the right operand and dW transposes both operands.
// A block writes 64x64 FP32 products. Its eight warps each own 32x16.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool Transpose>
__device__ __forceinline__ int ProductOffset(int i) {
  // XOR a 16-byte vector's column with the low bits of the source row.
  constexpr int pitch = Transpose ? 8 : 4;
  return i ^ ((i / pitch) & (pitch - 1));
}

template <bool Transpose, int Channels, typename T16>
__device__ __forceinline__ void PrefetchProduct(uint4 *shared, const T16 *src,
                                                int depth) {
  constexpr int pitch = Transpose ? 8 : 4;
  const int stride = Transpose ? Channels : depth;
#pragma unroll
  for (int i = threadIdx.x; i < 64 * 32 / 8; i += 256)
    CopyTile4(shared + ProductOffset<Transpose>(i),
              src + i / pitch * stride + i % pitch * 8);
}

template <bool Transpose>
__device__ __forceinline__ uint4 ProductOperand(const uint4 *shared, int row,
                                                int k) {
  int lane = threadIdx.x % 32;
  int r = row + lane % 16, col = k + 8 * (lane / 16);
  int i = Transpose ? (col + lane % 8) * 8 + r / 8 : r * 4 + col / 8;
  return LoadFragment<Transpose>(static_cast<unsigned>(
      __cvta_generic_to_shared(shared + ProductOffset<Transpose>(i))));
}
#endif

template <typename T16, bool TransposeA, bool TransposeB, int Channels = 512>
__global__ void MmaF4Product(const T16 *__restrict__ a,
                             const T16 *__restrict__ b, float *__restrict__ out,
                             int tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int m = TransposeA ? Channels : tiles,
            k = TransposeA ? tiles : Channels;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  const int wm = warp / 4 * 32, wn = warp % 4 * 16;
  __shared__ __align__(128) uint4 lhs[3][256], rhs[3][256];
  a += blockIdx.z * m * k + (TransposeA ? row : row * k);
  b += blockIdx.z * Channels * k + (TransposeB ? col : col * k);
  out += blockIdx.z * m * Channels + (row + wm) * Channels + col + wn;
  auto stage = [&](int t, int slot) {
    if (t < k) {
      PrefetchProduct<TransposeA, Channels>(
          lhs[slot], a + t * (TransposeA ? Channels : 1), k);
      PrefetchProduct<TransposeB, Channels>(
          rhs[slot], b + t * (TransposeB ? Channels : 1), k);
    }
    // Commit an empty group when draining the pipeline, so waiting one
    // group behind always completes the tile being read.
    CommitTile();
  };
  float4 acc[2][2] = {};
  stage(0, 0);
  stage(32, 1);
  for (int t = 0; t < k; t += 32) {
    int buf = t / 32 % 3;
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    stage(t + 64, (buf + 2) % 3);
#pragma unroll
    for (int j = 0; j < 32; j += 16) {
      uint4 w = ProductOperand<TransposeB>(rhs[buf], wn, j);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint4 x = ProductOperand<TransposeA>(lhs[buf], wm + 16 * i, j);
        MmaTile<T16>(x, w.x, w.z, acc[i][0]);
        MmaTile<T16>(x, w.y, w.w, acc[i][1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float *dst =
          out + (16 * i + lane / 4) * Channels + j * 8 + (lane % 4) * 2;
      float4 r = acc[i][j];
      *reinterpret_cast<float2 *>(dst) = make_float2(r.x, r.y);
      *reinterpret_cast<float2 *>(dst + 8 * Channels) = make_float2(r.z, r.w);
    }
  }
#endif
}

bool UseF4WeightGrad(const T &x, int side, int c) {
  return (side <= 8 && c >= 256) || (side == 16 && c == 128 && SupportsMma(x));
}
bool UseMmaProduct(const T &x, int side, int c, int tiles) {
  return (side == 4 || side == 8 || side == 16) && side * c == 2048 &&
         tiles % 64 == 0 && SupportsMma(x);
}

T TransformF4Input(const T &src, int n, int c, int side, cudaStream_t st) {
  int tiles = n * side * side / 16, count = tiles * c;
  auto a = std::make_shared<Tensor>(Shape{36, tiles, c}, src->Dtype(),
                                    src->GetDevice());
  auto launch = [&]<typename V>() {
    F4Tile<V, false><<<DivUp(count, 128), 128, 0, st>>>(
        static_cast<const V *>(src->DataPtr()), static_cast<V *>(a->DataPtr()),
        count, c, side);
  };
  if (src->Dtype() == DataType::kBFLOAT16)
    launch.template operator()<__nv_bfloat16>();
  else
    launch.template operator()<__half>();
  CUDA_CHECK(cudaGetLastError());
  return a;
}

template <bool Backward, bool Add = false>
T ConvolveF4(const T &src, const T &w, const T &dst, int n, int c, int side,
             cudaStream_t st) {
  const int tiles = n * side * side / 16;
  const int count = tiles * c, pairs = c * c;
  auto a = TransformF4Input(src, n, c, side, st);
  Scratch b(src, size_t(pairs) * 36 * 2), prod(src, size_t(count) * 36 * 4);
  auto launch = [&](const auto *x, cudaDataType_t dtype) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(x)>>;
    F4Tile<T16, true, Backward><<<DivUp(pairs, 128), 128, 0, st>>>(
        static_cast<const T16 *>(w->DataPtr()), static_cast<T16 *>(b.get()),
        pairs, c, side);
    CUDA_CHECK(cudaGetLastError());
    // At larger tile counts Lt wins on the 8x8 and 16x16 maps. At 4x4
    // the channel reduction stays long enough to hide the prefetch latency.
    if ((side == 4 || n <= 64) && UseMmaProduct(src, side, c, tiles)) {
      auto product = [&]<int C>() {
        MmaF4Product<T16, false, Backward, C>
            <<<dim3(C / 64, tiles / 64, 36), 256, 0, st>>>(
                static_cast<const T16 *>(a->DataPtr()),
                static_cast<const T16 *>(b.get()), prod.fget(), tiles);
        CUDA_CHECK(cudaGetLastError());
      };
      if (c == 128)
        product.template operator()<128>();
      else if (c == 256)
        product.template operator()<256>();
      else
        product.template operator()<512>();
    } else
      MultiplyAmp(src, st, Backward ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, c,
                  tiles, c, b.get(), a->DataPtr(), prod.get(), dtype,
                  CUDA_R_32F, 36);
    F4Output<T16, Add><<<DivUp(count, 128), 128, 0, st>>>(
        prod.fget(), static_cast<T16 *>(dst->DataPtr()), count, c, side);
    CUDA_CHECK(cudaGetLastError());
  };
  if (src->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(src->DataPtr()), CUDA_R_16BF);
  else
    launch(static_cast<const __half *>(src->DataPtr()), CUDA_R_16F);
  return a;
}

// A 4x4 input patch gives all 36 coefficients for one dW tile.
template <int Side>
__device__ __forceinline__ void TransformPatch(const float *src, float *dst,
                                               int step) {
  float data[4][6];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float4 z = *reinterpret_cast<const float4 *>(src + j * Side);
    float u[4] = {z.x, z.y, z.z, z.w};
    Transform6<true>(u, data[j]);
  }
#pragma unroll
  for (int j = 0; j < 6; j++) {
    float u[4] = {data[0][j], data[1][j], data[2][j], data[3][j]}, v[6];
    Transform6<true>(u, v);
#pragma unroll
    for (int k = 0; k < 6; k++) dst[(k * 6 + j) * step] = v[k];
  }
}

// FP32 F(4x4,3x3) filter gradient. Split the tile reduction between
// independent GEMMs to expose parallelism even for narrow filters.
template <bool Delta, int Side>
__global__ void WgradTiles(const float *__restrict__ input,
                           float *__restrict__ tiles, int channels, int pitch,
                           int per) {
  constexpr int extent = 6;
  constexpr int block = Side / 4;
  constexpr int area = block * block;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pitch) return;
  int plane = i / area, k = plane / channels;
  int c = plane - k * channels;
  int group = k / per, local = k - group * per;
  int step = channels * per * area;
  int tile = group * 36 * step +
             (Side >= 16 ? (c * per + local) * area + i % area
                         : (local * area + i % area) * channels + c);
  int yy = (i / block) % block * 4, xx = (i % block) * 4;
  const float *p = input + plane * (Side * Side);
  if constexpr (Delta) {
    TransformPatch<Side>(p + yy * Side + xx, tiles + tile, step);
  } else {
    float data[extent][6];
#pragma unroll
    for (int j = 0; j < extent; ++j) {
      int r = yy + j - 1;
      float x[6] = {};
      if (static_cast<unsigned>(r) < Side) {
        const float *row = p + r * Side + xx;
        float4 v = *reinterpret_cast<const float4 *>(row);
        x[0] = xx ? row[-1] : 0.f;
        x[1] = v.x;
        x[2] = v.y;
        x[3] = v.z;
        x[4] = v.w;
        x[5] = xx + 4 < Side ? row[4] : 0.f;
      }
      Transform6<false>(x, data[j]);
    }
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      float x[extent], y[6];
#pragma unroll
      for (int r = 0; r < extent; ++r) x[r] = data[r][j];
      Transform6<false>(x, y);
#pragma unroll
      for (int r = 0; r < 6; ++r) tiles[(r * 6 + j) * step + tile] = y[r];
    }
  }
}
// Scale G by three on each axis so that all filter coefficients are
// exactly representable. Remove the common factor of nine only once.
__device__ __forceinline__ float3 ProjectFilter(const float *a) {
  float ab = (a[1] + a[2]) * .5f, cd = (a[3] + a[4]) * .125f;
  return make_float3(a[0] * .75f - ab + cd,
                     (a[2] - a[1]) * .5f + (a[3] - a[4]) * .25f,
                     a[5] * 3.f - ab + 4.f * cd);
}
template <bool Rotate>
__global__ void WgradProject(const float *__restrict__ part,
                             float *__restrict__ dw, int pairs, int split) {
  __shared__ float sm[6][3][32];
  int l = threadIdx.x, r = threadIdx.y;
  int i = blockIdx.x * 32 + l;
  float a[6] = {};
  for (int k = 0; k < split; ++k) {
#pragma unroll
    for (int t = 0; t < 6; ++t) a[t] += part[(k * 36 + r * 6 + t) * pairs + i];
  }
  float3 v = ProjectFilter(a);
  sm[r][0][l] = v.x;
  sm[r][1][l] = v.y;
  sm[r][2][l] = v.z;
  __syncthreads();
  if (r < 3) {
#pragma unroll
    for (int t = 0; t < 6; ++t) a[t] = sm[t][r][l];
    v = ProjectFilter(a);
    constexpr float mult = 1.f / 9.f;
    int origin = i * 9 + (Rotate ? 8 - r : r);
    dw[origin] = v.x * mult;
    dw[origin + (Rotate ? -3 : 3)] = v.y * mult;
    dw[origin + (Rotate ? -6 : 6)] = v.z * mult;
  }
}
// dW = G^T ((B^T x B) (A dy A^T)^T) G. Each of the 36 GEMMs reduces
// the combined batch and tile dimension with FP32 accumulation.
void WgradAmpF4(const T &input_tiles, const T &dy, const T &dw, int n, int c,
                int side, cudaStream_t st) {
  const int tiles = n * side * side / 16;
  const int count = tiles * c;
  Scratch b(input_tiles, size_t(36) * count * 2),
      out(input_tiles, size_t(36) * c * c * 4);
  auto launch = [&](const auto *src, cudaDataType_t dt) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
    F4Tile<T16, false, false, true><<<DivUp(count, 128), 128, 0, st>>>(
        static_cast<const T16 *>(dy->DataPtr()), static_cast<T16 *>(b.get()),
        count, c, side);
    CUDA_CHECK(cudaGetLastError());
    auto product = [&]<int C>() {
      MmaF4Product<T16, true, true, C>
          <<<dim3(C / 64, C / 64, 36), 256, 0, st>>>(
              static_cast<const T16 *>(b.get()), src, out.fget(), tiles);
      CUDA_CHECK(cudaGetLastError());
    };
    // For dW the matrix reduction follows the tile axis. These larger
    // reductions amortize the three-stage pipeline even for bigger batches.
    if (side == 16 && c == 128 && SupportsMma(input_tiles))
      product.template operator()<128>();
    else if (side == 8 && c == 256 && SupportsMma(input_tiles))
      product.template operator()<256>();
    else if (UseMmaProduct(input_tiles, side, c, tiles))
      product.template operator()<512>();
    else
      MultiplyAmp(input_tiles, st, CUBLAS_OP_N, CUBLAS_OP_T, c, c, tiles,
                  input_tiles->DataPtr(), b.get(), out.get(), dt, CUDA_R_32F,
                  36);
    WgradProject<false>
        <<<c * c / 32, dim3(32, 6), 0, st>>>(out.fget(), F(dw), c * c, 1);
    CUDA_CHECK(cudaGetLastError());
  };
  if (input_tiles->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(input_tiles->DataPtr()),
           CUDA_R_16BF);
  else
    launch(static_cast<const __half *>(input_tiles->DataPtr()), CUDA_R_16F);
}
// Rotate the spatial filter for dX. Its channel axes are exchanged by GEMM.
__global__ void InputGradientFilter(const float *__restrict__ weight,
                                    float *__restrict__ out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float a[3][6];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float f[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) f[k] = weight[i * 9 + 8 - r * 3 - k];
    F4Transform<true>(f, a[r]);
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float x[3] = {a[0][k], a[1][k], a[2][k]}, t[6];
    F4Transform<true>(x, t);
#pragma unroll
    for (int r = 0; r < 6; ++r) out[(r * 6 + k) * count + i] = t[r];
  }
}
template <int Side, bool Add>
__global__ void InputGradientProject(float *__restrict__ prod,
                                     const float *__restrict__ x,
                                     float *__restrict__ dx, int batch,
                                     int channels, int pitch,
                                     const float *__restrict__ prior) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pitch) return;
  prod += blockIdx.y * 36 * pitch;
  const int offset = blockIdx.y * batch * channels * Side * Side;
  constexpr int blocks = Side / 4, area = blocks * blocks;
  int tile = Side <= 8 ? i / channels : i;
  int c = Side <= 8 ? i % channels : i / area / batch;
  int n = Side <= 8 ? tile / area : (i / area) % batch;
  int start = offset + (n * channels + c) * Side * Side +
              (tile % area / blocks) * Side * 4 + tile % blocks * 4;
  auto *out = dx + start;
  float tmp[6][4];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    float a[6];
#pragma unroll
    for (int r = 0; r < 6; ++r) a[r] = prod[(r * 6 + j) * pitch + i];
    F4Inverse(a, tmp[j]);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float a[6], b[4];
#pragma unroll
    for (int k = 0; k < 6; ++k) a[k] = tmp[k][r];
    F4Inverse(a, b);
    constexpr float f = 1.f / 9.f;
    auto v = make_float4(__fmul_rn(b[0], f), __fmul_rn(b[1], f),
                         __fmul_rn(b[2], f), __fmul_rn(b[3], f));
    if constexpr (Add) {
      float4 add = *reinterpret_cast<const float4 *>(prior + start + r * Side);
      v.x += add.x;
      v.y += add.y;
      v.z += add.z;
      v.w += add.w;
    }
    *reinterpret_cast<float4 *>(out + r * Side) = v;
  }
  // This thread is the sole reader of all 36 coefficients of its dX
  // tile. Reuse those slots for the transformed input required by dW.
  if constexpr (Side >= 16) {
    if (x) TransformPatch<Side>(x + start, prod + i, pitch);
  }
}

constexpr int kTileProductThreads = 128;

// Contract one transform coefficient per grid plane. Each block owns
// a 64 x 64 output tile. For a pair of transposed operands, permute
// the eight float4 columns by row. A warp reads distinct banks without
// padding. With just one transposed input the shorter row needs padding.
template <bool TA, bool TB>
__global__ void TileProducts(const float *__restrict__ src_a,
                             const float *__restrict__ src_b,
                             float *__restrict__ dst, int m, int n, int k) {
  static_assert(!TA || TB);
  constexpr int M = 64, N = 64, K = TA ? 32 : 16;
  constexpr int RA = TA ? 8 : 4, RB = TA ? 4 : 8;
  constexpr int T = M * N / RA / RB, PA = TA ? K : M,
                PB = TA ? K : (TB ? K + 4 : N);
  static_assert(T == kTileProductThreads);
  // XOR only the float4 index, preserving alignment and the lane order
  // within each vector for both asynchronous copies and register loads.
  auto shared_col = [](int row, int t) { return TA ? t ^ ((row & 7) * 4) : t; };
  __shared__ __align__(16) float sa[2][TA ? M : K][PA];
  __shared__ __align__(16) float sb[2][TB ? N : K][PB];
  const int i = threadIdx.x;
  const int mm = blockIdx.x * M, nn = blockIdx.y * N;
  // For large planes, dX reuses the same 36 filter coefficients in
  // every group of samples. The other non-transposed product has
  // exactly 36 batches and needs no extra groups.
  int batch_b = (!TA && !TB) ? blockIdx.z % 36 : blockIdx.z;
  const float *a = src_a + blockIdx.z * m * k, *b = src_b + batch_b * n * k;
  float *out = dst + blockIdx.z * m * n;
  auto load = [&](int kk, int slot) {
#pragma unroll
    for (int j = i * 4; j < M * K; j += T * 4) {
      if constexpr (TA)
        CopyTile4(sa[slot][j / K] + shared_col(j / K, j % K),
                  a + (mm + j / K) * k + kk + j % K);
      else
        CopyTile4(sa[slot][j / M] + j % M, a + (kk + j / M) * m + mm + j % M);
    }
#pragma unroll
    for (int j = i * 4; j < N * K; j += T * 4) {
      if constexpr (TB)
        CopyTile4(sb[slot][j / K] + shared_col(j / K, j % K),
                  b + (nn + j / K) * k + kk + j % K);
      else
        CopyTile4(sb[slot][j / N] + j % N, b + (kk + j / N) * n + nn + j % N);
    }
    CommitTile();
  };
  constexpr int A = M / RA, B = N / RB;
  const int tx = i % A, ty = i / A;
  auto col = [&](int t) { return TA ? tx + t * A : tx * RA + t; };
  auto row = [&](int t) {
    return TB ? ty + t * B : ty * 4 + t % 4 + (t / 4) * B * 4;
  };
  float acc[RB][RA] = {};
  load(0, 0);
  for (int kk = 0; kk < k; kk += K) {
    int slot = kk / K % 2;
    WaitForTile();
    if (kk + K < k) load(kk + K, 1 - slot);
    if constexpr (TA) {
#pragma unroll
      for (int t = 0; t < K; t += 4) {
        float4 u[RA], v[RB];
#pragma unroll
        for (int j = 0; j < RA; j++)
          u[j] = *reinterpret_cast<const float4 *>(sa[slot][col(j)] +
                                                   shared_col(col(j), t));
#pragma unroll
        for (int j = 0; j < RB; j++)
          v[j] = *reinterpret_cast<const float4 *>(sb[slot][row(j)] +
                                                   shared_col(row(j), t));
#pragma unroll
        for (int d = 0; d < RB; d++) {
#pragma unroll
          for (int j = 0; j < RA; j++) {
            // Explicit float4 reads keep the four products together.
            // Accumulate in ascending k order, as in the scalar loop.
            float &sum = acc[d][j];
            sum = __fmaf_rn(u[j].x, v[d].x, sum);
            sum = __fmaf_rn(u[j].y, v[d].y, sum);
            sum = __fmaf_rn(u[j].z, v[d].z, sum);
            sum = __fmaf_rn(u[j].w, v[d].w, sum);
          }
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < K; ++t) {
        float u[RA], v[RB];
#pragma unroll
        for (int j = 0; j < RA; ++j) u[j] = sa[slot][t][col(j)];
#pragma unroll
        for (int j = 0; j < RB; ++j)
          v[j] = TB ? sb[slot][row(j)][t] : sb[slot][t][row(j)];
#pragma unroll
        for (int d = 0; d < RB; ++d) {
#pragma unroll
          for (int j = 0; j < RA; ++j)
            acc[d][j] = __fmaf_rn(u[j], v[d], acc[d][j]);
        }
      }
    }
  }
#pragma unroll
  for (int d = 0; d < RB; ++d) {
    auto *to = out + (nn + row(d)) * m + mm;
    if constexpr (TA) {
#pragma unroll
      for (int j = 0; j < RA; ++j) to[col(j)] = acc[d][j];
    } else {
#pragma unroll
      for (int j = 0; j < RA; j += 4)
        *reinterpret_cast<float4 *>(to + col(j)) =
            make_float4(acc[d][j], acc[d][j + 1], acc[d][j + 2], acc[d][j + 3]);
    }
  }
}

template <bool TA, bool TB>
void TileGemm(cudaStream_t st, int m, int n, int k, int batches, const float *a,
              const float *b, float *out) {
  TileProducts<TA, TB>
      <<<dim3(m / 64, n / 64, batches), kTileProductThreads, 0, st>>>(a, b, out,
                                                                      m, n, k);
  CUDA_CHECK(cudaGetLastError());
}
// Write dW[k] as the inner product of x[p] and dY[p + 1 - k].
// The two-dimensional correlation with operands exchanged yields the
// rotated filter gradient. Now dW and dX share B^T dY B. After projecting dX,
// use its temporary to store A x A^T for the filter gradient.
template <int Side>
void WinogradBackward(const T &x, const T &dy, const T &w, const T &dx,
                      const T &dw, int n, int c, cudaStream_t st,
                      const T &prior = nullptr) {
  constexpr int area = Side * Side / 16;
  constexpr bool small = Side <= 8;
  const int per = small ? n : (Side == 16 && n % 32 == 0 ? 32 : 8);
  const int chunk =
      small ? n : std::min(n, Side == 16 ? 64 : (c <= 64 ? 32 : 16));
  const int splits = n / per, pairs = c * c, tiles = area * per,
            pitch = c * tiles;
  size_t bytes = size_t(36) * area * chunk * c * sizeof(float);
  Scratch shared(dy, bytes), work(dy, bytes);
  Scratch taps(dy, dw ? size_t(36) * pairs * splits * sizeof(float) : 0);
  // Small planes fit in a single chunk. After its dX product, the
  // transformed filter can be overwritten by the 36 dW products.
  const bool reuse = small && dw;
  Scratch filter(dy, dx && !reuse ? size_t(36) * pairs * sizeof(float) : 0);
  float *coefficients = reuse ? taps.fget() : filter.fget();
  if (dx) {
    InputGradientFilter<<<DivUp(pairs, 128), 128, 0, st>>>(F(w), coefficients,
                                                           pairs);
    CUDA_CHECK(cudaGetLastError());
  }
  for (int start = 0; start < n; start += chunk) {
    int count = std::min(chunk, n - start), groups = count / per;
    int offset = start * c * Side * Side;
    int points = pitch * groups;
    auto *v = shared.fget(), *a = work.fget();
    WgradTiles<false, Side>
        <<<DivUp(points, 128), 128, 0, st>>>(F(dy) + offset, v, c, points, per);
    CUDA_CHECK(cudaGetLastError());
    if (dx) {
      if constexpr (small) {
        if (tiles % 64 == 0)
          TileGemm<false, true>(st, c, tiles, c, 36, coefficients, v, a);
        else
          SgemmBatchedFp32(GetBlas(dx), CUBLAS_OP_N, CUBLAS_OP_N, c, tiles, c,
                           coefficients, c, pairs, v, c, pitch, 0.f, a, c,
                           pitch, 36);
      } else if (c % 64 == 0) {
        TileGemm<false, false>(st, tiles, c, c, 36 * groups, v, coefficients,
                               a);
      } else {
        for (int j = 0; j < groups; ++j) {
          int base = j * 36 * pitch;
          SgemmBatchedFp32(GetBlas(dx), CUBLAS_OP_N, CUBLAS_OP_T, tiles, c, c,
                           v + base, tiles, pitch, coefficients, c, pairs, 0.f,
                           a + base, tiles, pitch, 36);
        }
      }
      auto project = [&]<bool Add>() {
        InputGradientProject<Side, Add>
            <<<dim3(DivUp(pitch, 128), groups), 128, 0, st>>>(
                a, dw ? F(x) + offset : nullptr, F(dx) + offset, per, c, pitch,
                Add ? F(prior) + offset : nullptr);
      };
      if (prior)
        project.template operator()<true>();
      else
        project.template operator()<false>();
      CUDA_CHECK(cudaGetLastError());
    }
    if (dw) {
      if (small || !dx) {
        WgradTiles<true, Side><<<DivUp(points, 128), 128, 0, st>>>(
            F(x) + offset, a, c, points, per);
        CUDA_CHECK(cudaGetLastError());
      }
      float *out = taps.fget() + start / per * 36 * pairs;
      if constexpr (small) {
        if (tiles % 16 == 0)
          TileGemm<false, false>(st, c, c, tiles, 36, a, v, out);
        else
          SgemmBatchedFp32(GetBlas(x), CUBLAS_OP_N, CUBLAS_OP_T, c, c, tiles, a,
                           c, pitch, v, c, pitch, 0.f, out, c, pairs, 36);
      } else if (c % 64 == 0)
        TileGemm<true, true>(st, c, c, tiles, 36 * groups, a, v, out);
      else
        SgemmBatchedFp32(GetBlas(x), CUBLAS_OP_T, CUBLAS_OP_N, c, c, tiles, a,
                         tiles, pitch, v, tiles, pitch, 0.f, out, c, pairs,
                         36 * groups);
    }
  }
  if (dw) {
    WgradProject<true>
        <<<pairs / 32, dim3(32, 6), 0, st>>>(taps.fget(), F(dw), pairs, splits);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace
}  // namespace infini_train::kernels::cuda
