#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/vision/alignment.cuh"

#include <math_constants.h>

namespace infini_train::kernels::cuda {
namespace {
using T = std::shared_ptr<Tensor>;
using Ts = std::vector<T>;
using Shape = std::vector<int64_t>;
constexpr int kThreads = 256;
constexpr int kSgdVecChunk = kThreads * 4;
int Blocks(size_t n) { return int((n + kThreads - 1) / kThreads); }
cudaStream_t Stream(const T &t) {
  const auto d = t->GetDevice();
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(d.type())->GetStream(d))
      ->cuda_stream();
}
float *F(const T &t) {
  CHECK(t->Dtype() == DataType::kFLOAT32);
  return static_cast<float *>(t->DataPtr());
}
T Make(const T &x, const Shape &shape) {
  return std::make_shared<Tensor>(shape, x->Dtype(), x->GetDevice());
}

// Graph capture must not retain a pointer to temporary host shape data.
// Work in bytes to preserve all numeric dtypes, including offset views.
__global__ void ReorderImageKernel(const uint8_t *src, uint8_t *dst,
                                   int64_t bytes, int64_t channels,
                                   int64_t spatial, int64_t width, bool nhwc) {
  const int64_t byte = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (byte >= bytes) return;
  const int64_t i = byte / width;
  const int64_t plane = i / spatial;
  const int64_t packed =
      ((plane / channels * spatial + i % spatial) * channels +
       plane % channels) *
          width +
      byte % width;
  dst[nhwc ? packed : byte] = src[nhwc ? byte : packed];
}

void ReorderImage(T src, T dst) {
  CHECK(src->Dims().size() == 4 && src->Dims() == dst->Dims());
  CHECK(src->GetDevice() == dst->GetDevice() && src->Dtype() == dst->Dtype());
  CHECK(src->is_nhwc() != dst->is_nhwc());
  const auto &s = src->Dims();
  if (!src->NumElements()) return;
  const int64_t bytes = src->SizeInBytes();
  ReorderImageKernel<<<Blocks(bytes), kThreads, 0, Stream(src)>>>(
      static_cast<const uint8_t *>(src->DataPtr()),
      static_cast<uint8_t *>(dst->DataPtr()), bytes, s[1], s[2] * s[3],
      bytes / src->NumElements(), dst->is_nhwc());
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ float PtxClamp(float v, float cap) {
  float r;
  asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(v));
  asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(r), "f"(cap));
  return r;
}

__device__ __forceinline__ float PtxAddRelu(float a, float b) {
  float s, r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(s) : "f"(a), "f"(b));
  asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(s));
  return r;
}

__global__ void AddOne(int64_t *count) { ++*count; }
void IncrementBatchCounter(T counter) {
  CHECK(counter->Dtype() == DataType::kINT64 && counter->NumElements() == 1);
  AddOne<<<1, 1, 0, Stream(counter)>>>(
      static_cast<int64_t *>(counter->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
}

template <bool Backward>
__device__ __forceinline__ float ActivateOp(float v, float dy, float cap) {
  if constexpr (Backward) {
    return v > 0.f && v < cap ? dy : 0.f;
  } else {
    return PtxClamp(v, cap);
  }
}

template <bool Backward>
__global__ void Activate(const float *x, const float *dy, float *out, int64_t n,
                         float cap) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = ActivateOp<Backward>(x[i], Backward ? dy[i] : 0.f, cap);
}

template <bool Backward>
__global__ void ActivateVec4(const float *__restrict__ x,
                             const float *__restrict__ dy,
                             float *__restrict__ out, int64_t n, float cap) {
  int64_t n4 = n >> 2;
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 xv = reinterpret_cast<const float4 *>(x)[i];
    float4 gv = Backward ? reinterpret_cast<const float4 *>(dy)[i]
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ov = make_float4(ActivateOp<Backward>(xv.x, gv.x, cap),
                            ActivateOp<Backward>(xv.y, gv.y, cap),
                            ActivateOp<Backward>(xv.z, gv.z, cap),
                            ActivateOp<Backward>(xv.w, gv.w, cap));
    reinterpret_cast<float4 *>(out)[i] = ov;
  }
  int64_t tail = n4 << 2;
  if (i < n - tail) {
    int64_t idx = tail + i;
    out[idx] = ActivateOp<Backward>(x[idx], Backward ? dy[idx] : 0.f, cap);
  }
}

template <typename T16>
__device__ __forceinline__ float ToF32(T16 v) {
  if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
    return __bfloat162float(v);
  } else {
    return __half2float(v);
  }
}

template <typename T16>
__device__ __forceinline__ T16 FromF32(float v) {
  if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
    return __float2bfloat16(v);
  } else {
    return __float2half(v);
  }
}

template <typename T16, bool Backward>
__global__ void ActivateLow16Vec8(const T16 *__restrict__ x,
                                  const T16 *__restrict__ dy,
                                  T16 *__restrict__ out, int64_t n, float cap) {
  const int64_t n8 = n >> 3;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n8) {
    const uint4 xv = reinterpret_cast<const uint4 *>(x)[i];
    const uint4 gv = Backward ? reinterpret_cast<const uint4 *>(dy)[i]
                              : make_uint4(0, 0, 0, 0);
    auto proc = [cap](unsigned int xb, unsigned int gb) -> unsigned int {
      float2 xf, gf;
      if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
        xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xb));
        gf = Backward ? __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162 *>(&gb))
                      : make_float2(0.f, 0.f);
        __nv_bfloat162 r = __float22bfloat162_rn(
            make_float2(ActivateOp<Backward>(xf.x, gf.x, cap),
                        ActivateOp<Backward>(xf.y, gf.y, cap)));
        return *reinterpret_cast<unsigned int *>(&r);
      } else {
        xf = __half22float2(*reinterpret_cast<const __half2 *>(&xb));
        gf = Backward ? __half22float2(*reinterpret_cast<const __half2 *>(&gb))
                      : make_float2(0.f, 0.f);
        __half2 r = __float22half2_rn(
            make_float2(ActivateOp<Backward>(xf.x, gf.x, cap),
                        ActivateOp<Backward>(xf.y, gf.y, cap)));
        return *reinterpret_cast<unsigned int *>(&r);
      }
    };
    uint4 ov;
    ov.x = proc(xv.x, gv.x);
    ov.y = proc(xv.y, gv.y);
    ov.z = proc(xv.z, gv.z);
    ov.w = proc(xv.w, gv.w);
    reinterpret_cast<uint4 *>(out)[i] = ov;
  }
  const int64_t tail = n8 << 3;
  if (i < n - tail) {
    const int64_t idx = tail + i;
    out[idx] = FromF32<T16>(ActivateOp<Backward>(
        ToF32(x[idx]), Backward ? ToF32(dy[idx]) : 0.f, cap));
  }
}

template <typename T16, bool Backward>
__global__ void ActivateLow16Scalar(const T16 *__restrict__ x,
                                    const T16 *__restrict__ dy,
                                    T16 *__restrict__ out, int64_t n,
                                    float cap) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = FromF32<T16>(
        ActivateOp<Backward>(ToF32(x[i]), Backward ? ToF32(dy[i]) : 0.f, cap));
  }
}

T ReluForward(T x, float cap) {
  auto out = Make(x, x->Dims());
  out->set_nhwc(x->is_nhwc());
  const int64_t n = x->NumElements();
  if (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) {
    const bool vec = n >= 8 &&
                     (reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(out->DataPtr()) & 15) == 0;
    if (x->Dtype() == DataType::kBFLOAT16) {
      if (vec) {
        ActivateLow16Vec8<__nv_bfloat16, false>
            <<<Blocks(n >> 3), kThreads, 0, Stream(x)>>>(
                static_cast<const __nv_bfloat16 *>(x->DataPtr()), nullptr,
                static_cast<__nv_bfloat16 *>(out->DataPtr()), n, cap);
      } else {
        ActivateLow16Scalar<__nv_bfloat16, false>
            <<<Blocks(n), kThreads, 0, Stream(x)>>>(
                static_cast<const __nv_bfloat16 *>(x->DataPtr()), nullptr,
                static_cast<__nv_bfloat16 *>(out->DataPtr()), n, cap);
      }
    } else {
      if (vec) {
        ActivateLow16Vec8<__half, false>
            <<<Blocks(n >> 3), kThreads, 0, Stream(x)>>>(
                static_cast<const __half *>(x->DataPtr()), nullptr,
                static_cast<__half *>(out->DataPtr()), n, cap);
      } else {
        ActivateLow16Scalar<__half, false>
            <<<Blocks(n), kThreads, 0, Stream(x)>>>(
                static_cast<const __half *>(x->DataPtr()), nullptr,
                static_cast<__half *>(out->DataPtr()), n, cap);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
  }
  if (n >= 4 && (reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(out->DataPtr()) & 15) == 0) {
    ActivateVec4<false><<<Blocks(n >> 2), kThreads, 0, Stream(x)>>>(
        F(x), nullptr, F(out), n, cap);
  } else {
    Activate<false>
        <<<Blocks(n), kThreads, 0, Stream(x)>>>(F(x), nullptr, F(out), n, cap);
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}
T ReluBackward(T y, T dy, float cap) {
  auto out = Make(y, y->Dims());
  out->set_nhwc(y->is_nhwc());
  const int64_t n = y->NumElements();
  if (y->Dtype() == DataType::kBFLOAT16 || y->Dtype() == DataType::kFLOAT16) {
    if (dy->Dtype() != y->Dtype()) {
      dy = std::make_shared<Tensor>(dy->To(y->Dtype()));
    }
    const bool vec = n >= 8 &&
                     (reinterpret_cast<uintptr_t>(y->DataPtr()) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(out->DataPtr()) & 15) == 0;
    if (y->Dtype() == DataType::kBFLOAT16) {
      if (vec) {
        ActivateLow16Vec8<__nv_bfloat16, true>
            <<<Blocks(n >> 3), kThreads, 0, Stream(y)>>>(
                static_cast<const __nv_bfloat16 *>(y->DataPtr()),
                static_cast<const __nv_bfloat16 *>(dy->DataPtr()),
                static_cast<__nv_bfloat16 *>(out->DataPtr()), n, cap);
      } else {
        ActivateLow16Scalar<__nv_bfloat16, true>
            <<<Blocks(n), kThreads, 0, Stream(y)>>>(
                static_cast<const __nv_bfloat16 *>(y->DataPtr()),
                static_cast<const __nv_bfloat16 *>(dy->DataPtr()),
                static_cast<__nv_bfloat16 *>(out->DataPtr()), n, cap);
      }
    } else {
      if (vec) {
        ActivateLow16Vec8<__half, true>
            <<<Blocks(n >> 3), kThreads, 0, Stream(y)>>>(
                static_cast<const __half *>(y->DataPtr()),
                static_cast<const __half *>(dy->DataPtr()),
                static_cast<__half *>(out->DataPtr()), n, cap);
      } else {
        ActivateLow16Scalar<__half, true>
            <<<Blocks(n), kThreads, 0, Stream(y)>>>(
                static_cast<const __half *>(y->DataPtr()),
                static_cast<const __half *>(dy->DataPtr()),
                static_cast<__half *>(out->DataPtr()), n, cap);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
  }
  if (n >= 4 && (reinterpret_cast<uintptr_t>(y->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(out->DataPtr()) & 15) == 0) {
    ActivateVec4<true><<<Blocks(n >> 2), kThreads, 0, Stream(y)>>>(
        F(y), F(dy), F(out), n, cap);
  } else {
    Activate<true>
        <<<Blocks(n), kThreads, 0, Stream(y)>>>(F(y), F(dy), F(out), n, cap);
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}

// ============================================================================
// PTX Fused Add + ReLU (Forward & Dual-Output Backward)
// ============================================================================

__global__ void PtxAddReluFwdVec4(const float *__restrict__ a,
                                  const float *__restrict__ b,
                                  float *__restrict__ out, int64_t n) {
  const int64_t n4 = n >> 2;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    const float4 av = reinterpret_cast<const float4 *>(a)[i];
    const float4 bv = reinterpret_cast<const float4 *>(b)[i];
    const float4 ov =
        make_float4(PtxAddRelu(av.x, bv.x), PtxAddRelu(av.y, bv.y),
                    PtxAddRelu(av.z, bv.z), PtxAddRelu(av.w, bv.w));
    reinterpret_cast<float4 *>(out)[i] = ov;
  }
  const int64_t tail = n4 << 2;
  if (i < n - tail) {
    const int64_t idx = tail + i;
    out[idx] = PtxAddRelu(a[idx], b[idx]);
  }
}

__global__ void PtxAddReluFwdScalar(const float *__restrict__ a,
                                    const float *__restrict__ b,
                                    float *__restrict__ out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = PtxAddRelu(a[i], b[i]);
}

__global__ void PtxAddReluBwdVec4(const float *__restrict__ y,
                                  const float *__restrict__ dy,
                                  float *__restrict__ da,
                                  float *__restrict__ db, int64_t n) {
  const int64_t n4 = n >> 2;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    const float4 yv = reinterpret_cast<const float4 *>(y)[i];
    const float4 gv = reinterpret_cast<const float4 *>(dy)[i];
    const float4 ov =
        make_float4(yv.x > 0.f ? gv.x : 0.f, yv.y > 0.f ? gv.y : 0.f,
                    yv.z > 0.f ? gv.z : 0.f, yv.w > 0.f ? gv.w : 0.f);
    reinterpret_cast<float4 *>(da)[i] = ov;
    reinterpret_cast<float4 *>(db)[i] = ov;
  }
  const int64_t tail = n4 << 2;
  if (i < n - tail) {
    const int64_t idx = tail + i;
    const float g = y[idx] > 0.f ? dy[idx] : 0.f;
    da[idx] = g;
    db[idx] = g;
  }
}

__global__ void PtxAddReluBwdScalar(const float *__restrict__ y,
                                    const float *__restrict__ dy,
                                    float *__restrict__ da,
                                    float *__restrict__ db, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = y[i] > 0.f ? dy[i] : 0.f;
    da[i] = g;
    db[i] = g;
  }
}

template <typename T16>
__global__ void AddReluFwdLow16Vec8(const T16 *__restrict__ a,
                                    const T16 *__restrict__ b,
                                    T16 *__restrict__ out, int64_t n) {
  const int64_t n8 = n >> 3;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n8) {
    const uint4 av = reinterpret_cast<const uint4 *>(a)[i];
    const uint4 bv = reinterpret_cast<const uint4 *>(b)[i];
    auto proc = [](unsigned int ab, unsigned int bb) -> unsigned int {
      if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
        const float2 af =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&ab));
        const float2 bf =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bb));
        const __nv_bfloat162 r = __float22bfloat162_rn(
            make_float2(PtxAddRelu(af.x, bf.x), PtxAddRelu(af.y, bf.y)));
        return *reinterpret_cast<const unsigned int *>(&r);
      } else {
        const float2 af =
            __half22float2(*reinterpret_cast<const __half2 *>(&ab));
        const float2 bf =
            __half22float2(*reinterpret_cast<const __half2 *>(&bb));
        const __half2 r = __float22half2_rn(
            make_float2(PtxAddRelu(af.x, bf.x), PtxAddRelu(af.y, bf.y)));
        return *reinterpret_cast<const unsigned int *>(&r);
      }
    };
    uint4 ov;
    ov.x = proc(av.x, bv.x);
    ov.y = proc(av.y, bv.y);
    ov.z = proc(av.z, bv.z);
    ov.w = proc(av.w, bv.w);
    reinterpret_cast<uint4 *>(out)[i] = ov;
  }
  const int64_t tail = n8 << 3;
  if (i < n - tail) {
    const int64_t idx = tail + i;
    out[idx] = FromF32<T16>(PtxAddRelu(ToF32(a[idx]), ToF32(b[idx])));
  }
}

template <typename T16>
__global__ void AddReluBwdLow16Vec8(const T16 *__restrict__ y,
                                    const T16 *__restrict__ dy,
                                    T16 *__restrict__ da, T16 *__restrict__ db,
                                    int64_t n) {
  const int64_t n8 = n >> 3;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n8) {
    const uint4 yv = reinterpret_cast<const uint4 *>(y)[i];
    const uint4 gv = reinterpret_cast<const uint4 *>(dy)[i];
    auto proc = [](unsigned int yb, unsigned int gb) -> unsigned int {
      if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
        const float2 yf =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&yb));
        const __nv_bfloat162 g2 =
            *reinterpret_cast<const __nv_bfloat162 *>(&gb);
        const __nv_bfloat16 z = __float2bfloat16(0.f);
        __nv_bfloat162 r =
            __halves2bfloat162(yf.x > 0.f ? g2.x : z, yf.y > 0.f ? g2.y : z);
        return *reinterpret_cast<const unsigned int *>(&r);
      } else {
        const float2 yf =
            __half22float2(*reinterpret_cast<const __half2 *>(&yb));
        const __half2 g2 = *reinterpret_cast<const __half2 *>(&gb);
        const __half z = __float2half(0.f);
        __half2 r = __halves2half2(yf.x > 0.f ? __low2half(g2) : z,
                                   yf.y > 0.f ? __high2half(g2) : z);
        return *reinterpret_cast<const unsigned int *>(&r);
      }
    };
    uint4 ov;
    ov.x = proc(yv.x, gv.x);
    ov.y = proc(yv.y, gv.y);
    ov.z = proc(yv.z, gv.z);
    ov.w = proc(yv.w, gv.w);
    reinterpret_cast<uint4 *>(da)[i] = ov;
    reinterpret_cast<uint4 *>(db)[i] = ov;
  }
  const int64_t tail = n8 << 3;
  if (i < n - tail) {
    const int64_t idx = tail + i;
    const T16 g = ToF32(y[idx]) > 0.f ? dy[idx] : FromF32<T16>(0.f);
    da[idx] = g;
    db[idx] = g;
  }
}

T FusedAddReluForward(T a, T b) {
  CHECK(a->Dims() == b->Dims());
  CHECK(a->GetDevice() == b->GetDevice());
  CHECK(a->Dtype() == b->Dtype());
  CHECK(a->is_nhwc() == b->is_nhwc());
  auto out = Make(a, a->Dims());
  out->set_nhwc(a->is_nhwc() && b->is_nhwc());
  const int64_t n = a->NumElements();
  if (a->Dtype() == DataType::kBFLOAT16 || a->Dtype() == DataType::kFLOAT16) {
    AlignVisionRead(a);
    AlignVisionRead(b);
    const int blocks = std::max(1, Blocks(n >> 3));
    if (a->Dtype() == DataType::kBFLOAT16) {
      AddReluFwdLow16Vec8<__nv_bfloat16><<<blocks, kThreads, 0, Stream(a)>>>(
          static_cast<const __nv_bfloat16 *>(a->DataPtr()),
          static_cast<const __nv_bfloat16 *>(b->DataPtr()),
          static_cast<__nv_bfloat16 *>(out->DataPtr()), n);
    } else {
      AddReluFwdLow16Vec8<__half><<<blocks, kThreads, 0, Stream(a)>>>(
          static_cast<const __half *>(a->DataPtr()),
          static_cast<const __half *>(b->DataPtr()),
          static_cast<__half *>(out->DataPtr()), n);
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
  }
  if (n >= 4 && (reinterpret_cast<uintptr_t>(a->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(b->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(out->DataPtr()) & 15) == 0) {
    PtxAddReluFwdVec4<<<Blocks(n >> 2), kThreads, 0, Stream(a)>>>(F(a), F(b),
                                                                  F(out), n);
  } else {
    PtxAddReluFwdScalar<<<Blocks(n), kThreads, 0, Stream(a)>>>(F(a), F(b),
                                                               F(out), n);
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}

Ts FusedAddReluBackward(T y, T dy) {
  CHECK(y->Dims() == dy->Dims());
  CHECK(y->GetDevice() == dy->GetDevice());
  CHECK(y->Dtype() == dy->Dtype());
  CHECK(y->is_nhwc() == dy->is_nhwc());
  auto da = Make(y, y->Dims());
  auto db = Make(y, y->Dims());
  da->set_nhwc(y->is_nhwc());
  db->set_nhwc(y->is_nhwc());
  const int64_t n = y->NumElements();
  if (y->Dtype() == DataType::kBFLOAT16 || y->Dtype() == DataType::kFLOAT16) {
    AlignVisionRead(y);
    AlignVisionRead(dy);
    const int blocks = std::max(1, Blocks(n >> 3));
    if (y->Dtype() == DataType::kBFLOAT16) {
      AddReluBwdLow16Vec8<__nv_bfloat16><<<blocks, kThreads, 0, Stream(y)>>>(
          static_cast<const __nv_bfloat16 *>(y->DataPtr()),
          static_cast<const __nv_bfloat16 *>(dy->DataPtr()),
          static_cast<__nv_bfloat16 *>(da->DataPtr()),
          static_cast<__nv_bfloat16 *>(db->DataPtr()), n);
    } else {
      AddReluBwdLow16Vec8<__half><<<blocks, kThreads, 0, Stream(y)>>>(
          static_cast<const __half *>(y->DataPtr()),
          static_cast<const __half *>(dy->DataPtr()),
          static_cast<__half *>(da->DataPtr()),
          static_cast<__half *>(db->DataPtr()), n);
    }
    CUDA_CHECK(cudaGetLastError());
    return {da, db};
  }
  if (n >= 4 && (reinterpret_cast<uintptr_t>(y->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(da->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(db->DataPtr()) & 15) == 0) {
    PtxAddReluBwdVec4<<<Blocks(n >> 2), kThreads, 0, Stream(y)>>>(
        F(y), F(dy), F(da), F(db), n);
  } else {
    PtxAddReluBwdScalar<<<Blocks(n), kThreads, 0, Stream(y)>>>(F(y), F(dy),
                                                               F(da), F(db), n);
  }
  CUDA_CHECK(cudaGetLastError());
  return {da, db};
}

__global__ void PoolMax(const float *x, float *out, int64_t *index, int64_t n,
                        int h, int w, int oh, int ow, int k, int stride,
                        int pad) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t base = (i / (oh * ow)) * h * w;
  int sy = (i / ow % oh) * stride - pad, sx = (i % ow) * stride - pad;
  float high = -CUDART_INF_F;
  int64_t best = -1;
  for (int y = max(0, sy); y < min(h, sy + k); ++y)
    for (int xcol = max(0, sx); xcol < min(w, sx + k); ++xcol) {
      int64_t pos = base + y * w + xcol;
      float v = x[pos];
      if (best < 0 || v > high || isnan(v)) {
        best = pos;
        high = v;
      }
    }
  out[i] = high;
  index[i] = best;
}
std::vector<T> MaxPool2dForward(T x, int k, int stride, int pad) {
  CHECK(!x->is_nhwc());
  const auto &s = x->Dims();
  CHECK_EQ(s.size(), 4);
  CHECK_GE(s[2] + 2 * pad, k);
  CHECK_GE(s[3] + 2 * pad, k);
  Shape dims{s[0], s[1], (s[2] + 2 * pad - k) / stride + 1,
             (s[3] + 2 * pad - k) / stride + 1};
  auto out = Make(x, dims);
  auto idx = std::make_shared<Tensor>(dims, DataType::kINT64, x->GetDevice());
  PoolMax<<<Blocks(out->NumElements()), kThreads, 0, Stream(x)>>>(
      F(x), F(out), static_cast<int64_t *>(idx->DataPtr()), out->NumElements(),
      s[2], s[3], dims[2], dims[3], k, stride, pad);
  CUDA_CHECK(cudaGetLastError());
  return {out, idx};
}
__global__ void PoolMaxGrad(const float *dy, const int64_t *idx, float *dx,
                            int64_t n, int h, int w, int oh, int ow, int k,
                            int stride, int pad) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int y = i / w % h + pad, x = i % w + pad;
  int64_t base = (i / (h * w)) * oh * ow;
  float sum = 0;
  for (int oy = max(0, (y - k + stride) / stride); oy < min(oh, y / stride + 1);
       ++oy)
    for (int ox = max(0, (x - k + stride) / stride);
         ox < min(ow, x / stride + 1); ++ox) {
      int64_t j = base + oy * ow + ox;
      if (idx[j] == i) sum += dy[j];
    }
  dx[i] = sum;
}
T MaxPool2dBackward(T dy, T idx, Shape dims, int k, int stride, int pad) {
  auto dx = Make(dy, dims);
  PoolMaxGrad<<<Blocks(dx->NumElements()), kThreads, 0, Stream(dy)>>>(
      F(dy), static_cast<int64_t *>(idx->DataPtr()), F(dx), dx->NumElements(),
      dims[2], dims[3], dy->Dims()[2], dy->Dims()[3], k, stride, pad);
  CUDA_CHECK(cudaGetLastError());
  return dx;
}
__global__ void PoolAverage(const float *x, float *y, int spatial) {
  if (spatial <= 32) {
    if (threadIdx.x < 32) {
      float sum = threadIdx.x < spatial
                      ? x[int64_t(blockIdx.x) * spatial + threadIdx.x]
                      : 0.f;
      for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
      if (threadIdx.x == 0) y[blockIdx.x] = sum / spatial;
    }
    return;
  }
  using Sum = cub::BlockReduce<float, kThreads>;
  __shared__ typename Sum::TempStorage temp;
  float v = 0;
  for (int j = threadIdx.x; j < spatial; j += blockDim.x)
    v += x[int64_t(blockIdx.x) * spatial + j];
  v = Sum(temp).Sum(v);
  if (threadIdx.x == 0) y[blockIdx.x] = v / spatial;
}
template <int Spatial>
__global__ void PtxPoolAverage(const float *x, float *y, int64_t elements) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  float sum = i < elements ? x[i] : 0.f;
#pragma unroll
  for (int offset = Spatial / 2; offset > 0; offset /= 2) {
    float other;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
        : "=f"(other)
        : "f"(sum), "r"(offset));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(sum), "f"(other));
  }
  if (i < elements && threadIdx.x % Spatial == 0)
    y[i / Spatial] = sum / Spatial;
}
__global__ void PoolAverageGrad(const float *dy, float *dx, int64_t n,
                                int spatial) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dx[i] = dy[i / spatial] / spatial;
}
__global__ void PoolAverageGrad4(const float *dy, float4 *dx, int64_t n,
                                 int spatial) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float value = dy[i / (spatial / 4)] / spatial;
    dx[i] = make_float4(value, value, value, value);
  }
}
template <typename T16>
__global__ void PoolAverageNhwcLow16(const T16 *__restrict__ x,
                                     T16 *__restrict__ y, int N, int C,
                                     int spatial) {
  const int64_t total = int64_t(N) * C;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int n = static_cast<int>(idx / C);
  const int c = static_cast<int>(idx - int64_t(n) * C);
  const T16 *base = x + int64_t(n) * spatial * C + c;
  float sum = 0.f;
  for (int s = 0; s < spatial; ++s) sum += ToF32(base[int64_t(s) * C]);
  y[idx] = FromF32<T16>(sum / spatial);
}

// Adjacent threads write consecutive channels. A small spatial group
// reuses the same upstream value and division across several pixels.
constexpr int kPoolGroup = 8;

template <typename TDst>
__global__ void PoolAverageGradNhwcKernel(const float *__restrict__ dy,
                                          TDst *__restrict__ dx, int N, int C,
                                          int spatial) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= int64_t(N) * C) return;
  const int n = static_cast<int>(idx / C);
  const int64_t first = idx + int64_t(n) * (spatial - 1) * C;
  float v = dy[idx] / spatial;
  TDst out;
  if constexpr (std::is_same_v<TDst, float>)
    out = v;
  else
    out = FromF32<TDst>(v);
  for (int64_t start = blockIdx.y * kPoolGroup; start < spatial;
       start += gridDim.y * kPoolGroup) {
#pragma unroll
    for (int i = 0; i < kPoolGroup; ++i) {
      if (start + i < spatial) dx[first + (start + i) * C] = out;
    }
  }
}

__global__ void PtxPoolAverage64(const float *__restrict__ x,
                                 float *__restrict__ y, int64_t nc) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t ch = int64_t(blockIdx.x) * 8 + warp;
  if (ch >= nc) return;
  const float *base = x + ch * 64;
  float sum = base[lane] + base[lane + 32];
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  if (lane == 0) y[ch] = sum / 64.f;
}

T GlobalAvgForward(T x) {
  CHECK(!x->is_nhwc() || x->Dtype() != DataType::kFLOAT32);
  const auto &s = x->Dims();
  CHECK_EQ(s.size(), 4);
  auto y = Make(x, {s[0], s[1], 1, 1});
  const auto spatial = s[2] * s[3];
  if (x->is_nhwc() &&
      (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16)) {
    const int64_t nc = s[0] * s[1];
    if (x->Dtype() == DataType::kBFLOAT16) {
      PoolAverageNhwcLow16<__nv_bfloat16>
          <<<Blocks(nc), kThreads, 0, Stream(x)>>>(
              static_cast<const __nv_bfloat16 *>(x->DataPtr()),
              static_cast<__nv_bfloat16 *>(y->DataPtr()), s[0], s[1], spatial);
    } else {
      PoolAverageNhwcLow16<__half><<<Blocks(nc), kThreads, 0, Stream(x)>>>(
          static_cast<const __half *>(x->DataPtr()),
          static_cast<__half *>(y->DataPtr()), s[0], s[1], spatial);
    }
    CUDA_CHECK(cudaGetLastError());
    return y;
  }
  if (spatial == 4) {
    PtxPoolAverage<4><<<Blocks(x->NumElements()), kThreads, 0, Stream(x)>>>(
        F(x), F(y), x->NumElements());
  } else if (spatial == 16) {
    PtxPoolAverage<16><<<Blocks(x->NumElements()), kThreads, 0, Stream(x)>>>(
        F(x), F(y), x->NumElements());
  } else if (spatial == 64) {
    const int64_t nc = s[0] * s[1];
    PtxPoolAverage64<<<int((nc + 7) / 8), kThreads, 0, Stream(x)>>>(F(x), F(y),
                                                                    nc);
  } else {
    PoolAverage<<<s[0] * s[1], kThreads, 0, Stream(x)>>>(F(x), F(y), spatial);
  }
  CUDA_CHECK(cudaGetLastError());
  return y;
}
T GlobalAvgBackward(T dy, Shape dims) {
  auto dx = Make(dy, dims);
  const int spatial = dims[2] * dims[3];
  const int64_t elements = dx->NumElements();
  if (spatial % 4 == 0)
    PoolAverageGrad4<<<Blocks(elements / 4), kThreads, 0, Stream(dy)>>>(
        F(dy), reinterpret_cast<float4 *>(F(dx)), elements / 4, spatial);
  else
    PoolAverageGrad<<<Blocks(elements), kThreads, 0, Stream(dy)>>>(
        F(dy), F(dx), elements, spatial);
  CUDA_CHECK(cudaGetLastError());
  return dx;
}
T GlobalAvgBackwardTyped(T dy, Shape dims, DataType out_dtype, bool out_nhwc) {
  if (!out_nhwc && out_dtype == DataType::kFLOAT32) {
    return GlobalAvgBackward(dy, dims);
  }
  auto dx = std::make_shared<Tensor>(dims, out_dtype, dy->GetDevice());
  dx->set_nhwc(out_nhwc);
  const int N = static_cast<int>(dims[0]), C = static_cast<int>(dims[1]),
            spatial = static_cast<int>(dims[2] * dims[3]);
  if (dy->Dtype() != DataType::kFLOAT32) {
    dy = std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
  }
  if (out_nhwc) {
    const dim3 grid(Blocks(int64_t(N) * C),
                    std::min(65535, (spatial - 1) / kPoolGroup + 1));
    auto run = [&](auto *out) {
      PoolAverageGradNhwcKernel<<<grid, kThreads, 0, Stream(dy)>>>(
          F(dy), out, N, C, spatial);
    };
    if (out_dtype == DataType::kBFLOAT16)
      run(static_cast<__nv_bfloat16 *>(dx->DataPtr()));
    else if (out_dtype == DataType::kFLOAT16)
      run(static_cast<__half *>(dx->DataPtr()));
    else
      run(F(dx));
    CUDA_CHECK(cudaGetLastError());
    return dx;
  }
  auto dx32 = GlobalAvgBackward(dy, dims);
  return std::make_shared<Tensor>(dx32->To(out_dtype));
}
__global__ void MomentumSgd(float *p, const float *g, float *v, int64_t n,
                            float lr, float momentum, float decay) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float d = fmaf(decay, p[i], g[i]);
  if (v) {
    d = fmaf(momentum, v[i], d);
    v[i] = d;
  }
  p[i] = fmaf(-lr, d, p[i]);
}
void SGDUpdate(T p, T grad, T velocity, float lr, float momentum, float decay) {
  MomentumSgd<<<Blocks(p->NumElements()), kThreads, 0, Stream(p)>>>(
      F(p), F(grad), velocity ? F(velocity) : nullptr, p->NumElements(), lr,
      momentum, decay);
  CUDA_CHECK(cudaGetLastError());
}

struct SgdTensorDesc {
  float *param;
  const float *grad;
  float *velocity;
  int64_t numel;
};

__device__ __forceinline__ void SgdStepOne(float &p, float g, float *v,
                                           float neg_lr, float momentum,
                                           float decay, float *status) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(decay), "f"(p), "f"(g));
  if (v) {
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(d)
        : "f"(momentum), "f"(*v), "f"(d));
    *v = d;
  }
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(p) : "f"(neg_lr), "f"(d), "f"(p));
  if (status && !isfinite(p)) atomicExch(status, CUDART_NAN_F);
}

// Stay below the 4 KiB kernel-parameter limit even with the LR and scaling
// arguments. Passing descriptors by value lets a graph capture the addresses
// of gradients allocated by its own backward pass.
constexpr int kSgdBatch = 104;
struct SgdBatch {
  SgdTensorDesc descs[kSgdBatch];
  int offsets[kSgdBatch];
};
static_assert(sizeof(SgdBatch) + 64 <= 4096);

__global__ void FusedMomentumSgdKernel(
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && \
    (__CUDACC_VER_MAJOR__ >= 12)
    const __grid_constant__ SgdBatch batch,
#else
    const SgdBatch batch,
#endif
    int num_tensors, int chunks, const float *__restrict__ lr_dev,
    float lr_scalar, float momentum, float decay, float grad_scale,
    float *status) {
  const auto *descs = batch.descs;
  const auto *offsets = batch.offsets;
  // The ordinary path assigns one block to each chunk. A smaller grid
  // can share the device with concurrent gradient kernels.
  for (int64_t bid = blockIdx.x; bid < chunks; bid += gridDim.x) {
    int lo = 0, hi = num_tensors - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      if (offsets[mid] <= bid) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const SgdTensorDesc desc = descs[lo];
    const int64_t local_bid = bid - offsets[lo];
    const float neg_lr = -(lr_dev ? *lr_dev : lr_scalar);
    const int64_t n = desc.numel;
    float *p = desc.param;
    const float *g = desc.grad;
    float *v = desc.velocity;

    const bool aligned = ((reinterpret_cast<uintptr_t>(p) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(g) & 15) == 0) &&
                         (!v || (reinterpret_cast<uintptr_t>(v) & 15) == 0);
    if (aligned) {
      const int64_t n4 = n >> 2;
      const int64_t vid = int64_t(local_bid) * blockDim.x + threadIdx.x;
      if (vid < n4) {
        float4 pv = reinterpret_cast<float4 *>(p)[vid];
        const float4 gv = reinterpret_cast<const float4 *>(g)[vid];
        if (v) {
          float4 vv = reinterpret_cast<float4 *>(v)[vid];
          SgdStepOne(pv.x, __fmul_rn(gv.x, grad_scale), &vv.x, neg_lr, momentum,
                     decay, status);
          SgdStepOne(pv.y, __fmul_rn(gv.y, grad_scale), &vv.y, neg_lr, momentum,
                     decay, status);
          SgdStepOne(pv.z, __fmul_rn(gv.z, grad_scale), &vv.z, neg_lr, momentum,
                     decay, status);
          SgdStepOne(pv.w, __fmul_rn(gv.w, grad_scale), &vv.w, neg_lr, momentum,
                     decay, status);
          reinterpret_cast<float4 *>(v)[vid] = vv;
        } else {
          SgdStepOne(pv.x, __fmul_rn(gv.x, grad_scale), nullptr, neg_lr,
                     momentum, decay, status);
          SgdStepOne(pv.y, __fmul_rn(gv.y, grad_scale), nullptr, neg_lr,
                     momentum, decay, status);
          SgdStepOne(pv.z, __fmul_rn(gv.z, grad_scale), nullptr, neg_lr,
                     momentum, decay, status);
          SgdStepOne(pv.w, __fmul_rn(gv.w, grad_scale), nullptr, neg_lr,
                     momentum, decay, status);
        }
        reinterpret_cast<float4 *>(p)[vid] = pv;
      }
      const int64_t tail = n4 << 2;
      if (local_bid == 0 && threadIdx.x < n - tail) {
        const int64_t idx = tail + threadIdx.x;
        SgdStepOne(p[idx], __fmul_rn(g[idx], grad_scale), v ? &v[idx] : nullptr,
                   neg_lr, momentum, decay, status);
      }
    } else {
      const int64_t base = int64_t(local_bid) * kSgdVecChunk + threadIdx.x;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int64_t idx = base + int64_t(k) * blockDim.x;
        if (idx < n) {
          SgdStepOne(p[idx], __fmul_rn(g[idx], grad_scale),
                     v ? &v[idx] : nullptr, neg_lr, momentum, decay, status);
        }
      }
    }
  }
}

void SGDFusedUpdate(std::vector<T> params, std::vector<T> grads,
                    std::vector<T> vels, T lr_dev, float lr_scalar,
                    float momentum, float decay, float grad_scale, T status,
                    bool overlap) {
  const int n = static_cast<int>(params.size());
  int block_limit = 0;
  if (overlap && n > 0) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                      params[0]->GetDevice().index()));
    block_limit = std::max(1, sms / 4);
  }
  for (int start = 0; start < n; start += kSgdBatch) {
    SgdBatch batch{};
    int total_blocks = 0;
    const int size = std::min(n - start, kSgdBatch);
    for (int j = 0; j < size; ++j) {
      const int i = start + j;
      const int64_t numel = static_cast<int64_t>(params[i]->NumElements());
      batch.descs[j] = {F(params[i]), F(grads[i]),
                        vels[i] ? F(vels[i]) : nullptr, numel};
      batch.offsets[j] = total_blocks;
      total_blocks += std::max(
          1, static_cast<int>((numel + kSgdVecChunk - 1) / kSgdVecChunk));
    }
    const int blocks =
        block_limit ? std::min(total_blocks, block_limit) : total_blocks;
    FusedMomentumSgdKernel<<<blocks, kThreads, 0, Stream(params[start])>>>(
        batch, size, total_blocks, lr_dev ? F(lr_dev) : nullptr, lr_scalar,
        momentum, decay, grad_scale, status ? F(status) : nullptr);
    CUDA_CHECK(cudaGetLastError());
  }
}

__global__ void ScaleFloat4Kernel(float *__restrict__ data, float scale,
                                  int64_t numel) {
  const int64_t n4 = numel >> 2;
  const int64_t vid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vid < n4) {
    float4 v = reinterpret_cast<float4 *>(data)[vid];
    v.x *= scale;
    v.y *= scale;
    v.z *= scale;
    v.w *= scale;
    reinterpret_cast<float4 *>(data)[vid] = v;
  }
  const int64_t tail = n4 << 2;
  if (vid < numel - tail) {
    data[tail + vid] *= scale;
  }
}

__global__ void ScaleScalarKernel(float *data, float scale, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) data[i] *= scale;
}
void ScaleBufferInplace(T buf, float scale) {
  const int64_t n = static_cast<int64_t>(buf->NumElements());
  if (n <= 0 || scale == 1.f) return;
  if (reinterpret_cast<uintptr_t>(buf->DataPtr()) & 15) {
    ScaleScalarKernel<<<Blocks(n), kThreads, 0, Stream(buf)>>>(F(buf), scale,
                                                               n);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int64_t n4 = std::max<int64_t>(1, n >> 2);
  const int blocks = static_cast<int>((n4 + kThreads - 1) / kThreads);
  ScaleFloat4Kernel<<<blocks, kThreads, 0, Stream(buf)>>>(F(buf), scale, n);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace
#define VISION_KERNEL(name) \
  REGISTER_KERNEL(Device::DeviceType::kCUDA, name, name)
VISION_KERNEL(ReorderImage)
VISION_KERNEL(IncrementBatchCounter)
VISION_KERNEL(ReluForward)
VISION_KERNEL(ReluBackward)
VISION_KERNEL(FusedAddReluForward)
VISION_KERNEL(FusedAddReluBackward)
VISION_KERNEL(MaxPool2dForward)
VISION_KERNEL(MaxPool2dBackward)
VISION_KERNEL(GlobalAvgForward)
VISION_KERNEL(GlobalAvgBackward)
VISION_KERNEL(GlobalAvgBackwardTyped)
VISION_KERNEL(SGDUpdate)
VISION_KERNEL(SGDFusedUpdate)
VISION_KERNEL(ScaleBufferInplace)
#undef VISION_KERNEL
}  // namespace infini_train::kernels::cuda
