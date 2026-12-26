#pragma once

// Private types, stream and storage helpers for the cuDNN vision backend.

#include <cstdint>
#include <memory>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using T = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
using Ts = std::vector<T>;
constexpr float kOne = 1.f, kZero = 0.f;
constexpr int kThreads = 256;

cudaStream_t Stream(const T &x) {
  auto device = x->GetDevice();
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

cublasHandle_t GetBlas(const T &x) {
  auto device = x->GetDevice();
  return static_cast<core::cuda::CudaBlasHandle *>(
             core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
      ->cublas_handle();
}

T Make(const T &x, const Shape &s) {
  return std::make_shared<Tensor>(s, DataType::kFLOAT32, x->GetDevice());
}
float *F(const T &t) {
  CHECK(t->Dtype() == DataType::kFLOAT32);
  return static_cast<float *>(t->DataPtr());
}
int DivUp(int64_t n, int d) { return static_cast<int>((n + d - 1) / d); }

struct Scratch {
  T buffer;
  Scratch(const T &x, size_t bytes) {
    if (bytes)
      buffer = std::make_shared<Tensor>(Shape{static_cast<int64_t>(bytes)},
                                        DataType::kUINT8, x->GetDevice());
  }
  void *get() { return buffer ? buffer->DataPtr() : nullptr; }
  float *fget() { return static_cast<float *>(get()); }
};

void SgemmFp32(cublasHandle_t bh, cublasOperation_t ta, cublasOperation_t tb,
               int m, int n, int k, const float *a, int lda, const float *b,
               int ldb, float beta, float *c, int ldc) {
  CUBLAS_CHECK(cublasGemmEx(bh, ta, tb, m, n, k, &kOne, a, CUDA_R_32F, lda, b,
                            CUDA_R_32F, ldb, &beta, c, CUDA_R_32F, ldc,
                            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}
void SgemmBatchedFp32(cublasHandle_t bh, cublasOperation_t ta,
                      cublasOperation_t tb, int m, int n, int k, const float *a,
                      int lda, int64_t stride_a, const float *b, int ldb,
                      int64_t stride_b, float beta, float *c, int ldc,
                      int64_t stride_c, int batch) {
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      bh, ta, tb, m, n, k, &kOne, a, CUDA_R_32F, lda, stride_a, b, CUDA_R_32F,
      ldb, stride_b, &beta, c, CUDA_R_32F, ldc, stride_c, batch,
      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

template <typename TDst, typename TSrc>
__device__ __forceinline__ TDst CastElem(TSrc v) {
  return static_cast<TDst>(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16
CastElem<__nv_bfloat16, float>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ float CastElem<float, __nv_bfloat16>(
    __nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ __half CastElem<__half, float>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float CastElem<float, __half>(__half v) {
  return __half2float(v);
}

template <typename T16>
struct Vec2Type;
template <>
struct Vec2Type<__nv_bfloat16> {
  using type = __nv_bfloat162;
  static __device__ __forceinline__ float2 ToFloat2(type v) {
    return __bfloat1622float2(v);
  }
  static __device__ __forceinline__ type FromFloat2(float2 v) {
    return __float22bfloat162_rn(v);
  }
};
template <>
struct Vec2Type<__half> {
  using type = __half2;
  static __device__ __forceinline__ float2 ToFloat2(type v) {
    return __half22float2(v);
  }
  static __device__ __forceinline__ type FromFloat2(float2 v) {
    return __float22half2_rn(v);
  }
};

__global__ void ReduceSplitsKernel(const float *__restrict__ partial,
                                   float *__restrict__ out, int numel,
                                   int splits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  float sum = 0.f;
  for (int sp = 0; sp < splits; ++sp) sum += partial[size_t(sp) * numel + i];
  out[i] = sum;
}

template <int Columns, int Rows, int FilterChannels = 0, int Plane = 9>
__device__ __forceinline__ void ReduceGradBlock(
    const float *__restrict__ partial, float *__restrict__ out, int size,
    int splits, int block) {
  int tid = threadIdx.x;
  int c = tid % Columns, r = tid / Columns;
  int i = block * Columns + c;
  float sum = 0.f;
  if (i < size) {
#pragma unroll 4
    for (int j = r; j < splits; j += Rows) sum += partial[size_t(j) * size + i];
  }
  constexpr int warps = Rows * Columns / 32;
  __shared__ float totals[warps][Columns];
#pragma unroll
  for (int d = 16; d >= Columns; d >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, d);
  if ((tid & 31) < Columns) totals[tid / 32][c] = sum;
  __syncthreads();
  if (r == 0 && i < size) {
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < warps; ++k) total += totals[k][c];
    // Optionally transpose the last two axes (Plane, FilterChannels)
    // while reducing, e.g. OHWI to OIHW for a 3x3 filter.
    if constexpr (FilterChannels > 0)
      i = (i / (FilterChannels * Plane) * FilterChannels + i % FilterChannels) *
              Plane +
          (i / FilterChannels) % Plane;
    out[i] = total;
  }
}

template <int Columns, int Rows, int FilterChannels = 0, int Plane = 9>
__global__ void ReduceGradGrid(const float *__restrict__ partial,
                               float *__restrict__ out, int size, int splits) {
  ReduceGradBlock<Columns, Rows, FilterChannels, Plane>(partial, out, size,
                                                        splits, blockIdx.x);
}

// On a joint depthwise backward the filter and input derivatives are
// independent. Put small filter reductions in extra blocks of the BN
// apply grid, using the same partitions as the standalone launch.
struct FilterReduction {
  const float *partial = nullptr;
  float *result = nullptr;
  int size = 0, count = 0, blocks = 0;

  __host__ __device__ static int Columns(int size, int count) {
    if (count >= 128 && size < 3072) return 8;
    if (count >= 24 && size <= 32768) return 16;
    return 0;
  }
  __device__ void Store(int block) const {
    if (Columns(size, count) == 8)
      ReduceGradBlock<8, 32>(partial, result, size, count, block);
    else
      ReduceGradBlock<16, 16>(partial, result, size, count, block);
  }
};

// Small filters launch too few blocks if one thread walks all partials.
// Use parallel rows to hide memory latency on long split reductions.
void ReduceSplits(const float *values, float *result, int size, int count,
                  cudaStream_t stream) {
  const int columns = FilterReduction::Columns(size, count);
  if (columns == 8) {
    ReduceGradGrid<8, 32>
        <<<DivUp(size, 8), 256, 0, stream>>>(values, result, size, count);
  } else if (columns == 16) {
    ReduceGradGrid<16, 16>
        <<<DivUp(size, 16), 256, 0, stream>>>(values, result, size, count);
  } else {
    ReduceSplitsKernel<<<DivUp(size, kThreads), kThreads, 0, stream>>>(
        values, result, size, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void NchwToNhwcKernel(const float *__restrict__ src,
                                 float *__restrict__ dst, int C, int S) {
  __shared__ float tile[32][33];
  const int n = blockIdx.z;
  const int x = blockIdx.x * 32 + threadIdx.x;
  const int y = blockIdx.y * 32 + threadIdx.y;
  const float *s_n = src + size_t(n) * C * S;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (y + j < C && x < S)
      tile[threadIdx.y + j][threadIdx.x] = s_n[size_t(y + j) * S + x];
  }
  __syncthreads();
  const int tx = blockIdx.y * 32 + threadIdx.x;
  const int ty = blockIdx.x * 32 + threadIdx.y;
  float *d_n = dst + size_t(n) * S * C;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (ty + j < S && tx < C)
      d_n[size_t(ty + j) * C + tx] = tile[threadIdx.x][threadIdx.y + j];
  }
}

void LaunchNchwToNhwc(const float *src, float *dst, int N, int C, int S,
                      cudaStream_t st) {
  dim3 block(32, 8);
  dim3 grid(DivUp(S, 32), DivUp(C, 32), N);
  NchwToNhwcKernel<<<grid, block, 0, st>>>(src, dst, C, S);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace
}  // namespace infini_train::kernels::cuda
