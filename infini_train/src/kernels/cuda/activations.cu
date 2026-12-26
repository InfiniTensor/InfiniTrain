#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;

template <typename T>
struct ActVecTraits {
  static constexpr int kVec = 1;
  __device__ __forceinline__ static void Load(const T *ptr, float out[1]) {
    out[0] = common::cuda::Cast<float>(*ptr);
  }
  __device__ __forceinline__ static void Store(T *ptr, const float in[1]) {
    *ptr = common::cuda::Cast<T>(in[0]);
  }
};

template <>
struct ActVecTraits<float> {
  static constexpr int kVec = 4;
  __device__ __forceinline__ static void Load(const float *ptr, float out[4]) {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ __forceinline__ static void Store(float *ptr, const float in[4]) {
    *reinterpret_cast<float4 *>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
  }
};

template <>
struct ActVecTraits<__nv_bfloat16> {
  static constexpr int kVec = 8;
  __device__ __forceinline__ static void Load(const __nv_bfloat16 *ptr,
                                              float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
  __device__ __forceinline__ static void Store(__nv_bfloat16 *ptr,
                                               const float in[8]) {
    uint4 raw;
    auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  }
};

template <>
struct ActVecTraits<__half> {
  static constexpr int kVec = 8;
  __device__ __forceinline__ static void Load(const __half *ptr, float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
  __device__ __forceinline__ static void Store(__half *ptr, const float in[8]) {
    uint4 raw;
    auto *h = reinterpret_cast<__half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2half2_rn(in[2 * i], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  }
};

template <typename T, bool kVectorized>
__global__ void ReLUForwardKernel(const T *__restrict__ x, T *__restrict__ y,
                                  int64_t numel) {
  const int64_t gid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (kVectorized && ActVecTraits<T>::kVec > 1) {
    constexpr int kVec = ActVecTraits<T>::kVec;
    const int64_t vec_count = numel / kVec;
    if (gid < vec_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[gid];
        auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i] = __hmax2(h[i], zero2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[gid];
        auto *h = reinterpret_cast<__half2 *>(&raw);
        const __half2 zero2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i] = __hmax2(h[i], zero2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = raw;
      } else {
        float vals[kVec];
        ActVecTraits<T>::Load(x + gid * kVec, vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          vals[i] = vals[i] > 0.0f ? vals[i] : 0.0f;
        }
        ActVecTraits<T>::Store(y + gid * kVec, vals);
      }
#else
      float vals[kVec];
      ActVecTraits<T>::Load(x + gid * kVec, vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        vals[i] = vals[i] > 0.0f ? vals[i] : 0.0f;
      }
      ActVecTraits<T>::Store(y + gid * kVec, vals);
#endif
    }
    const int64_t tail = numel - vec_count * kVec;
    if (gid < tail) {
      const int64_t sidx = vec_count * kVec + gid;
      const float v = common::cuda::Cast<float>(x[sidx]);
      y[sidx] = common::cuda::Cast<T>(v > 0.0f ? v : 0.0f);
    }
  } else {
    if (gid < numel) {
      const float v = common::cuda::Cast<float>(x[gid]);
      y[gid] = common::cuda::Cast<T>(v > 0.0f ? v : 0.0f);
    }
  }
}

template <typename T, bool kVectorized>
__global__ void ReLUBackwardKernel(const T *__restrict__ x,
                                   const T *__restrict__ dy, T *__restrict__ dx,
                                   int64_t numel) {
  const int64_t gid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (kVectorized && ActVecTraits<T>::kVec > 1) {
    constexpr int kVec = ActVecTraits<T>::kVec;
    const int64_t vec_count = numel / kVec;
    if (gid < vec_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 x_raw = reinterpret_cast<const uint4 *>(x)[gid];
        uint4 dy_raw = reinterpret_cast<const uint4 *>(dy)[gid];
        const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
        auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dy_u32[i] &= __hgt2_mask(xh[i], zero2);
        }
        reinterpret_cast<uint4 *>(dx)[gid] = dy_raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        const uint4 x_raw = reinterpret_cast<const uint4 *>(x)[gid];
        uint4 dy_raw = reinterpret_cast<const uint4 *>(dy)[gid];
        const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
        auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
        const __half2 zero2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dy_u32[i] &= __hgt2_mask(xh[i], zero2);
        }
        reinterpret_cast<uint4 *>(dx)[gid] = dy_raw;
      } else {
        float x_vals[kVec];
        float dy_vals[kVec];
        ActVecTraits<T>::Load(x + gid * kVec, x_vals);
        ActVecTraits<T>::Load(dy + gid * kVec, dy_vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          dy_vals[i] = x_vals[i] > 0.0f ? dy_vals[i] : 0.0f;
        }
        ActVecTraits<T>::Store(dx + gid * kVec, dy_vals);
      }
#else
      float x_vals[kVec];
      float dy_vals[kVec];
      ActVecTraits<T>::Load(x + gid * kVec, x_vals);
      ActVecTraits<T>::Load(dy + gid * kVec, dy_vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dy_vals[i] = x_vals[i] > 0.0f ? dy_vals[i] : 0.0f;
      }
      ActVecTraits<T>::Store(dx + gid * kVec, dy_vals);
#endif
    }
    const int64_t tail = numel - vec_count * kVec;
    if (gid < tail) {
      const int64_t sidx = vec_count * kVec + gid;
      const float v = common::cuda::Cast<float>(x[sidx]);
      dx[sidx] = v > 0.0f ? dy[sidx] : common::cuda::Cast<T>(0.0f);
    }
  } else {
    if (gid < numel) {
      const float v = common::cuda::Cast<float>(x[gid]);
      dx[gid] = v > 0.0f ? dy[gid] : common::cuda::Cast<T>(0.0f);
    }
  }
}

template <typename T, bool kVectorized>
__global__ void ReLU6ForwardKernel(const T *__restrict__ x, T *__restrict__ y,
                                   int64_t numel) {
  const int64_t gid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (kVectorized && ActVecTraits<T>::kVec > 1) {
    constexpr int kVec = ActVecTraits<T>::kVec;
    const int64_t vec_count = numel / kVec;
    if (gid < vec_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[gid];
        auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
        const __nv_bfloat162 six2 = __float2bfloat162_rn(6.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i] = __hmin2(__hmax2(h[i], zero2), six2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[gid];
        auto *h = reinterpret_cast<__half2 *>(&raw);
        const __half2 zero2 = __float2half2_rn(0.0f);
        const __half2 six2 = __float2half2_rn(6.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i] = __hmin2(__hmax2(h[i], zero2), six2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = raw;
      } else {
        float vals[kVec];
        ActVecTraits<T>::Load(x + gid * kVec, vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float v = vals[i];
          vals[i] = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
        }
        ActVecTraits<T>::Store(y + gid * kVec, vals);
      }
#else
      float vals[kVec];
      ActVecTraits<T>::Load(x + gid * kVec, vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float v = vals[i];
        vals[i] = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
      }
      ActVecTraits<T>::Store(y + gid * kVec, vals);
#endif
    }
    const int64_t tail = numel - vec_count * kVec;
    if (gid < tail) {
      const int64_t sidx = vec_count * kVec + gid;
      const float v = common::cuda::Cast<float>(x[sidx]);
      const float clamped = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
      y[sidx] = common::cuda::Cast<T>(clamped);
    }
  } else {
    if (gid < numel) {
      const float v = common::cuda::Cast<float>(x[gid]);
      const float clamped = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
      y[gid] = common::cuda::Cast<T>(clamped);
    }
  }
}

template <typename T, bool kVectorized>
__global__ void ReLU6BackwardKernel(const T *__restrict__ x,
                                    const T *__restrict__ dy,
                                    T *__restrict__ dx, int64_t numel) {
  const int64_t gid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (kVectorized && ActVecTraits<T>::kVec > 1) {
    constexpr int kVec = ActVecTraits<T>::kVec;
    const int64_t vec_count = numel / kVec;
    if (gid < vec_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 x_raw = reinterpret_cast<const uint4 *>(x)[gid];
        uint4 dy_raw = reinterpret_cast<const uint4 *>(dy)[gid];
        const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
        auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
        const __nv_bfloat162 six2 = __float2bfloat162_rn(6.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dy_u32[i] &= (__hgt2_mask(xh[i], zero2) & __hlt2_mask(xh[i], six2));
        }
        reinterpret_cast<uint4 *>(dx)[gid] = dy_raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        const uint4 x_raw = reinterpret_cast<const uint4 *>(x)[gid];
        uint4 dy_raw = reinterpret_cast<const uint4 *>(dy)[gid];
        const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
        auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
        const __half2 zero2 = __float2half2_rn(0.0f);
        const __half2 six2 = __float2half2_rn(6.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dy_u32[i] &= (__hgt2_mask(xh[i], zero2) & __hlt2_mask(xh[i], six2));
        }
        reinterpret_cast<uint4 *>(dx)[gid] = dy_raw;
      } else {
        float x_vals[kVec];
        float dy_vals[kVec];
        ActVecTraits<T>::Load(x + gid * kVec, x_vals);
        ActVecTraits<T>::Load(dy + gid * kVec, dy_vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float v = x_vals[i];
          dy_vals[i] = (v > 0.0f && v < 6.0f) ? dy_vals[i] : 0.0f;
        }
        ActVecTraits<T>::Store(dx + gid * kVec, dy_vals);
      }
#else
      float x_vals[kVec];
      float dy_vals[kVec];
      ActVecTraits<T>::Load(x + gid * kVec, x_vals);
      ActVecTraits<T>::Load(dy + gid * kVec, dy_vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float v = x_vals[i];
        dy_vals[i] = (v > 0.0f && v < 6.0f) ? dy_vals[i] : 0.0f;
      }
      ActVecTraits<T>::Store(dx + gid * kVec, dy_vals);
#endif
    }
    const int64_t tail = numel - vec_count * kVec;
    if (gid < tail) {
      const int64_t sidx = vec_count * kVec + gid;
      const float v = common::cuda::Cast<float>(x[sidx]);
      dx[sidx] =
          (v > 0.0f && v < 6.0f) ? dy[sidx] : common::cuda::Cast<T>(0.0f);
    }
  } else {
    if (gid < numel) {
      const float v = common::cuda::Cast<float>(x[gid]);
      dx[gid] = (v > 0.0f && v < 6.0f) ? dy[gid] : common::cuda::Cast<T>(0.0f);
    }
  }
}

template <typename T, bool kVectorized>
__global__ void AddReLUForwardKernel(const T *__restrict__ a,
                                     const T *__restrict__ b, T *__restrict__ y,
                                     int64_t numel) {
  const int64_t gid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (kVectorized && ActVecTraits<T>::kVec > 1) {
    constexpr int kVec = ActVecTraits<T>::kVec;
    const int64_t vec_count = numel / kVec;
    if (gid < vec_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 a_raw = reinterpret_cast<const uint4 *>(a)[gid];
        const uint4 b_raw = reinterpret_cast<const uint4 *>(b)[gid];
        uint4 y_raw;
        const auto *ah = reinterpret_cast<const __nv_bfloat162 *>(&a_raw);
        const auto *bh = reinterpret_cast<const __nv_bfloat162 *>(&b_raw);
        auto *yh = reinterpret_cast<__nv_bfloat162 *>(&y_raw);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          yh[i] = __hmax2(__hadd2(ah[i], bh[i]), zero2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = y_raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        const uint4 a_raw = reinterpret_cast<const uint4 *>(a)[gid];
        const uint4 b_raw = reinterpret_cast<const uint4 *>(b)[gid];
        uint4 y_raw;
        const auto *ah = reinterpret_cast<const __half2 *>(&a_raw);
        const auto *bh = reinterpret_cast<const __half2 *>(&b_raw);
        auto *yh = reinterpret_cast<__half2 *>(&y_raw);
        const __half2 zero2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          yh[i] = __hmax2(__hadd2(ah[i], bh[i]), zero2);
        }
        reinterpret_cast<uint4 *>(y)[gid] = y_raw;
      } else {
        float a_vals[kVec];
        float b_vals[kVec];
        ActVecTraits<T>::Load(a + gid * kVec, a_vals);
        ActVecTraits<T>::Load(b + gid * kVec, b_vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float s = a_vals[i] + b_vals[i];
          a_vals[i] = s > 0.0f ? s : 0.0f;
        }
        ActVecTraits<T>::Store(y + gid * kVec, a_vals);
      }
#else
      float a_vals[kVec];
      float b_vals[kVec];
      ActVecTraits<T>::Load(a + gid * kVec, a_vals);
      ActVecTraits<T>::Load(b + gid * kVec, b_vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float s = a_vals[i] + b_vals[i];
        a_vals[i] = s > 0.0f ? s : 0.0f;
      }
      ActVecTraits<T>::Store(y + gid * kVec, a_vals);
#endif
    }
    const int64_t tail = numel - vec_count * kVec;
    if (gid < tail) {
      const int64_t sidx = vec_count * kVec + gid;
      const float s = common::cuda::Cast<float>(a[sidx]) +
                      common::cuda::Cast<float>(b[sidx]);
      y[sidx] = common::cuda::Cast<T>(s > 0.0f ? s : 0.0f);
    }
  } else {
    if (gid < numel) {
      const float s =
          common::cuda::Cast<float>(a[gid]) + common::cuda::Cast<float>(b[gid]);
      y[gid] = common::cuda::Cast<T>(s > 0.0f ? s : 0.0f);
    }
  }
}

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return output;
  }
  const cudaStream_t stream = GetCurrentCudaStream(device);
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto y_addr = reinterpret_cast<uintptr_t>(output->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        constexpr int kVec = ActVecTraits<T>::kVec;
        const bool can_vec =
            (kVec > 1) && ((x_addr & 15U) == 0U) && ((y_addr & 15U) == 0U);
        if (can_vec) {
          const int64_t vec_count = numel / kVec;
          const int num_blocks = std::max<int>(
              1, static_cast<int>((vec_count + kBlockSize - 1) / kBlockSize));
          ReLUForwardKernel<T, true><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        } else {
          const int num_blocks =
              static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
          ReLUForwardKernel<T, false><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        }
      },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  const cudaStream_t stream = GetCurrentCudaStream(device);
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto dy_addr = reinterpret_cast<uintptr_t>(grad_output->DataPtr());
  const auto dx_addr = reinterpret_cast<uintptr_t>(grad_input->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        constexpr int kVec = ActVecTraits<T>::kVec;
        const bool can_vec = (kVec > 1) && ((x_addr & 15U) == 0U) &&
                             ((dy_addr & 15U) == 0U) && ((dx_addr & 15U) == 0U);
        if (can_vec) {
          const int64_t vec_count = numel / kVec;
          const int num_blocks = std::max<int>(
              1, static_cast<int>((vec_count + kBlockSize - 1) / kBlockSize));
          ReLUBackwardKernel<T, true><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        } else {
          const int num_blocks =
              static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
          ReLUBackwardKernel<T, false><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        }
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return output;
  }
  const cudaStream_t stream = GetCurrentCudaStream(device);
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto y_addr = reinterpret_cast<uintptr_t>(output->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        constexpr int kVec = ActVecTraits<T>::kVec;
        const bool can_vec =
            (kVec > 1) && ((x_addr & 15U) == 0U) && ((y_addr & 15U) == 0U);
        if (can_vec) {
          const int64_t vec_count = numel / kVec;
          const int num_blocks = std::max<int>(
              1, static_cast<int>((vec_count + kBlockSize - 1) / kBlockSize));
          ReLU6ForwardKernel<T, true><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        } else {
          const int num_blocks =
              static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
          ReLU6ForwardKernel<T, false><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        }
      },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  const cudaStream_t stream = GetCurrentCudaStream(device);
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto dy_addr = reinterpret_cast<uintptr_t>(grad_output->DataPtr());
  const auto dx_addr = reinterpret_cast<uintptr_t>(grad_input->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        constexpr int kVec = ActVecTraits<T>::kVec;
        const bool can_vec = (kVec > 1) && ((x_addr & 15U) == 0U) &&
                             ((dy_addr & 15U) == 0U) && ((dx_addr & 15U) == 0U);
        if (can_vec) {
          const int64_t vec_count = numel / kVec;
          const int num_blocks = std::max<int>(
              1, static_cast<int>((vec_count + kBlockSize - 1) / kBlockSize));
          ReLU6BackwardKernel<T, true><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        } else {
          const int num_blocks =
              static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
          ReLU6BackwardKernel<T, false><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        }
      },
      "CUDA ReLU6Backward");
  return grad_input;
}

std::shared_ptr<Tensor> AddReLUForward(const std::shared_ptr<Tensor> &a,
                                       const std::shared_ptr<Tensor> &b) {
  auto device = a->GetDevice();
  auto output = std::make_shared<Tensor>(a->Dims(), a->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(a->NumElements());
  if (numel == 0) {
    return output;
  }
  const cudaStream_t stream = GetCurrentCudaStream(device);
  const auto a_addr = reinterpret_cast<uintptr_t>(a->DataPtr());
  const auto b_addr = reinterpret_cast<uintptr_t>(b->DataPtr());
  const auto y_addr = reinterpret_cast<uintptr_t>(output->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      a->Dtype(),
      [=]<typename T>() {
        constexpr int kVec = ActVecTraits<T>::kVec;
        const bool can_vec = (kVec > 1) && ((a_addr & 15U) == 0U) &&
                             ((b_addr & 15U) == 0U) && ((y_addr & 15U) == 0U);
        if (can_vec) {
          const int64_t vec_count = numel / kVec;
          const int num_blocks = std::max<int>(
              1, static_cast<int>((vec_count + kBlockSize - 1) / kBlockSize));
          AddReLUForwardKernel<T, true><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(a->DataPtr()),
              static_cast<const T *>(b->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        } else {
          const int num_blocks =
              static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
          AddReLUForwardKernel<T, false><<<num_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(a->DataPtr()),
              static_cast<const T *>(b->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        }
      },
      "CUDA AddReLUForward");
  return output;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACTIVATION_KERNEL(ReLUForward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLUBackward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Forward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Backward)
REGISTER_CUDA_ACTIVATION_KERNEL(AddReLUForward)

#undef REGISTER_CUDA_ACTIVATION_KERNEL
