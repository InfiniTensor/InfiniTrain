#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
template <typename T, int VecSize>
struct __align__(sizeof(T) * VecSize) AlignedOptVec {
  T val[VecSize];
};

template <typename T>
constexpr int kOptVecSize = 16 / sizeof(T);

inline bool Is16ByteAligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool UseSgdV18() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_SGD_V18");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

constexpr int kMultiTensorChunk = 192;
constexpr size_t kSgdVecsPerBlock = 2048;   // 8192 floats = 32 KB per CTA
constexpr size_t kZeroVecsPerBlock = 2048;  // 32 KB per CTA

inline size_t GetSgdChunkLimit() {
  static const size_t limit = []() -> size_t {
    const char *env = std::getenv("INFINITRAIN_SGD_CHUNK");
    if (env != nullptr) {
      const long v = std::strtol(env, nullptr, 10);
      if (v >= 1 && v <= kMultiTensorChunk) {
        return static_cast<size_t>(v);
      }
    }
    return static_cast<size_t>(kMultiTensorChunk);
  }();
  return limit;
}

struct MultiTensorSgdArgs {
  int num_tensors;
  const float *grads[kMultiTensorChunk];
  float *params[kMultiTensorChunk];
  float *bufs[kMultiTensorChunk];
  __nv_bfloat16 *bf16_shadows[kMultiTensorChunk];
  size_t numels[kMultiTensorChunk];
  int block_offsets[kMultiTensorChunk + 1];
};

struct MultiTensorZeroArgs {
  int num_tensors;
  void *ptrs[kMultiTensorChunk];
  size_t bytes[kMultiTensorChunk];
  int block_offsets[kMultiTensorChunk + 1];
};

__device__ __forceinline__ int FindTensorForBlock(const int *offsets,
                                                  int num_tensors, int bid) {
  int lo = 0;
  int hi = num_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (offsets[mid] <= bid) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

template <typename T, int VecSize>
__global__ __launch_bounds__(256) void AccumulateGradVecKernel(
    const T *__restrict__ grad_ptr, float rate, T *__restrict__ tensor_ptr,
    size_t num_elements) {
  using VecT = AlignedOptVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const T rate_t = common::cuda::Cast<T>(rate);
  if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
    const uint4 *__restrict__ g4 = reinterpret_cast<const uint4 *>(grad_ptr);
    uint4 *__restrict__ t4 = reinterpret_cast<uint4 *>(tensor_ptr);
    if (rate == 1.0f) {
      for (size_t vid =
               static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           vid < num_vecs; vid += stride) {
        const uint4 gv = g4[vid];
        uint4 tv = t4[vid];
        const __nv_bfloat162 *gp =
            reinterpret_cast<const __nv_bfloat162 *>(&gv);
        __nv_bfloat162 *tp = reinterpret_cast<__nv_bfloat162 *>(&tv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          tp[i] = __hadd2(tp[i], gp[i]);
        }
        t4[vid] = tv;
      }
    } else {
      const __nv_bfloat162 rate2 = __bfloat162bfloat162(rate_t);
      for (size_t vid =
               static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           vid < num_vecs; vid += stride) {
        const uint4 gv = g4[vid];
        uint4 tv = t4[vid];
        const __nv_bfloat162 *gp =
            reinterpret_cast<const __nv_bfloat162 *>(&gv);
        __nv_bfloat162 *tp = reinterpret_cast<__nv_bfloat162 *>(&tv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          tp[i] = __hfma2(gp[i], rate2, tp[i]);
        }
        t4[vid] = tv;
      }
    }
  } else {
    for (size_t vid =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vid < num_vecs; vid += stride) {
      const VecT gv = *reinterpret_cast<const VecT *>(grad_ptr + vid * VecSize);
      VecT tv = *reinterpret_cast<VecT *>(tensor_ptr + vid * VecSize);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        tv.val[i] += common::cuda::Mul(gv.val[i], rate_t);
      }
      *reinterpret_cast<VecT *>(tensor_ptr + vid * VecSize) = tv;
    }
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_t);
  }
}

template <bool HasShadows, bool UseV18>
__global__ __launch_bounds__(256) void MultiTensorSGDStepFP32Kernel(
    MultiTensorSgdArgs args, float learning_rate,
    const float *__restrict__ lr_dev_ptr, float momentum, float weight_decay,
    bool nesterov, bool has_momentum_buf) {
  const float lr = (lr_dev_ptr != nullptr) ? *lr_dev_ptr : learning_rate;
  const int bid = static_cast<int>(blockIdx.x);
  const int t = FindTensorForBlock(args.block_offsets, args.num_tensors, bid);
  const size_t local_blk = static_cast<size_t>(bid - args.block_offsets[t]);
  const size_t n = args.numels[t];
  const float *__restrict__ g = args.grads[t];
  float *__restrict__ p = args.params[t];
  float *__restrict__ b = args.bufs[t];
  __nv_bfloat16 *__restrict__ s = HasShadows ? args.bf16_shadows[t] : nullptr;

  if constexpr (UseV18 && HasShadows) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(p) |
          reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(s)) &
         15ULL) == 0ULL;
    if (aligned16 && s != nullptr && n >= 8) {
      const size_t n8 = n / 8;
      constexpr size_t kVec8PerBlk = kSgdVecsPerBlock / 2;
      const size_t v8_start = local_blk * kVec8PerBlk;
      const size_t v8_end =
          (v8_start + kVec8PerBlk < n8) ? (v8_start + kVec8PerBlk) : n8;
      const float4 *__restrict__ g4 = reinterpret_cast<const float4 *>(g);
      float4 *__restrict__ p4 = reinterpret_cast<float4 *>(p);
      float4 *__restrict__ b4 = reinterpret_cast<float4 *>(b);
      uint4 *__restrict__ s4 = reinterpret_cast<uint4 *>(s);
      for (size_t v8 = v8_start + threadIdx.x; v8 < v8_end; v8 += blockDim.x) {
        const size_t i0 = v8 * 2;
        const size_t i1 = i0 + 1;
        const float4 gv0 = __ldcs(g4 + i0);
        const float4 gv1 = __ldcs(g4 + i1);
        const float4 pv0 = p4[i0];
        const float4 pv1 = p4[i1];
        const float4 bv0 = (b4 != nullptr && has_momentum_buf)
                               ? b4[i0]
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 bv1 = (b4 != nullptr && has_momentum_buf)
                               ? b4[i1]
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float dp[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
        float pp[8] = {pv0.x, pv0.y, pv0.z, pv0.w, pv1.x, pv1.y, pv1.z, pv1.w};
        float bp[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (weight_decay != 0.0f) {
            dp[i] = fmaf(weight_decay, pp[i], dp[i]);
          }
          if (momentum != 0.0f) {
            float nb = dp[i];
            if (has_momentum_buf) {
              nb = fmaf(momentum, bp[i], nb);
            }
            bp[i] = nb;
            dp[i] = nesterov ? fmaf(momentum, nb, dp[i]) : nb;
          }
          pp[i] = fmaf(-lr, dp[i], pp[i]);
        }
        if (b4 != nullptr && momentum != 0.0f) {
          b4[i0] = make_float4(bp[0], bp[1], bp[2], bp[3]);
          b4[i1] = make_float4(bp[4], bp[5], bp[6], bp[7]);
        }
        p4[i0] = make_float4(pp[0], pp[1], pp[2], pp[3]);
        p4[i1] = make_float4(pp[4], pp[5], pp[6], pp[7]);
        __nv_bfloat162 sb[4];
        sb[0] = __float22bfloat162_rn(make_float2(pp[0], pp[1]));
        sb[1] = __float22bfloat162_rn(make_float2(pp[2], pp[3]));
        sb[2] = __float22bfloat162_rn(make_float2(pp[4], pp[5]));
        sb[3] = __float22bfloat162_rn(make_float2(pp[6], pp[7]));
        s4[v8] = *reinterpret_cast<const uint4 *>(sb);
      }
      if (v8_end == n8) {
        const size_t tail_start = n8 * 8;
        for (size_t idx = tail_start + threadIdx.x; idx < n;
             idx += blockDim.x) {
          float pv = p[idx];
          float dp = g[idx];
          if (weight_decay != 0.0f) {
            dp = fmaf(weight_decay, pv, dp);
          }
          if (momentum != 0.0f) {
            float nb = dp;
            if (has_momentum_buf) {
              nb = fmaf(momentum, b[idx], nb);
            }
            b[idx] = nb;
            dp = nesterov ? fmaf(momentum, nb, dp) : nb;
          }
          const float new_p = fmaf(-lr, dp, pv);
          p[idx] = new_p;
          s[idx] = __float2bfloat16(new_p);
        }
      }
      return;
    }
  }

  const bool aligned =
      ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(p) |
        reinterpret_cast<uintptr_t>(b)) &
       15ULL) == 0ULL &&
      (!HasShadows || s == nullptr ||
       (reinterpret_cast<uintptr_t>(s) & 7ULL) == 0ULL);
  if (aligned && n >= 4) {
    const size_t n4 = n / 4;
    const size_t v_start = local_blk * kSgdVecsPerBlock;
    const size_t v_end =
        (v_start + kSgdVecsPerBlock < n4) ? (v_start + kSgdVecsPerBlock) : n4;
    const float4 *__restrict__ g4 = reinterpret_cast<const float4 *>(g);
    float4 *__restrict__ p4 = reinterpret_cast<float4 *>(p);
    float4 *__restrict__ b4 = reinterpret_cast<float4 *>(b);
    uint2 *__restrict__ s2 =
        (HasShadows && s != nullptr) ? reinterpret_cast<uint2 *>(s) : nullptr;
    for (size_t vid = v_start + threadIdx.x; vid < v_end; vid += blockDim.x) {
      const float4 gv = UseV18 ? __ldcs(g4 + vid) : g4[vid];
      const float4 pv = p4[vid];
      const float4 bv = (b4 != nullptr && has_momentum_buf)
                            ? b4[vid]
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float dp[4] = {gv.x, gv.y, gv.z, gv.w};
      float pp[4] = {pv.x, pv.y, pv.z, pv.w};
      float bp[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (weight_decay != 0.0f) {
          dp[i] = fmaf(weight_decay, pp[i], dp[i]);
        }
        if (momentum != 0.0f) {
          float nb = dp[i];
          if (has_momentum_buf) {
            nb = fmaf(momentum, bp[i], nb);
          }
          bp[i] = nb;
          dp[i] = nesterov ? fmaf(momentum, nb, dp[i]) : nb;
        }
        pp[i] = fmaf(-lr, dp[i], pp[i]);
      }
      if (b4 != nullptr && momentum != 0.0f) {
        b4[vid] = make_float4(bp[0], bp[1], bp[2], bp[3]);
      }
      p4[vid] = make_float4(pp[0], pp[1], pp[2], pp[3]);
      if constexpr (HasShadows) {
        if (s2 != nullptr) {
          __nv_bfloat162 sb[2];
          sb[0] = __float22bfloat162_rn(make_float2(pp[0], pp[1]));
          sb[1] = __float22bfloat162_rn(make_float2(pp[2], pp[3]));
          s2[vid] = *reinterpret_cast<const uint2 *>(sb);
        }
      }
    }
    if (v_end == n4) {
      const size_t tail_start = n4 * 4;
      for (size_t idx = tail_start + threadIdx.x; idx < n; idx += blockDim.x) {
        float pv = p[idx];
        float dp = g[idx];
        if (weight_decay != 0.0f) {
          dp = fmaf(weight_decay, pv, dp);
        }
        if (momentum != 0.0f) {
          float nb = dp;
          if (has_momentum_buf) {
            nb = fmaf(momentum, b[idx], nb);
          }
          b[idx] = nb;
          dp = nesterov ? fmaf(momentum, nb, dp) : nb;
        }
        const float new_p = fmaf(-lr, dp, pv);
        p[idx] = new_p;
        if constexpr (HasShadows) {
          if (s != nullptr) {
            s[idx] = __float2bfloat16(new_p);
          }
        }
      }
    }
  } else {
    const size_t e_start = local_blk * (kSgdVecsPerBlock * 4);
    const size_t e_end = (e_start + kSgdVecsPerBlock * 4 < n)
                             ? (e_start + kSgdVecsPerBlock * 4)
                             : n;
    for (size_t idx = e_start + threadIdx.x; idx < e_end; idx += blockDim.x) {
      float pv = p[idx];
      float dp = g[idx];
      if (weight_decay != 0.0f) {
        dp = fmaf(weight_decay, pv, dp);
      }
      if (momentum != 0.0f) {
        float nb = dp;
        if (has_momentum_buf) {
          nb = fmaf(momentum, b[idx], nb);
        }
        b[idx] = nb;
        dp = nesterov ? fmaf(momentum, nb, dp) : nb;
      }
      const float new_p = fmaf(-lr, dp, pv);
      p[idx] = new_p;
      if constexpr (HasShadows) {
        if (s != nullptr) {
          s[idx] = __float2bfloat16(new_p);
        }
      }
    }
  }
}

__global__ void MultiTensorZeroKernel(MultiTensorZeroArgs args) {
  const int bid = static_cast<int>(blockIdx.x);
  const int t = FindTensorForBlock(args.block_offsets, args.num_tensors, bid);
  const size_t local_blk = static_cast<size_t>(bid - args.block_offsets[t]);
  const size_t n_bytes = args.bytes[t];
  uint8_t *__restrict__ base = static_cast<uint8_t *>(args.ptrs[t]);

  if (((reinterpret_cast<uintptr_t>(base) & 15ULL) == 0ULL) && n_bytes >= 16) {
    const size_t n16 = n_bytes / 16;
    const size_t v_start = local_blk * kZeroVecsPerBlock;
    const size_t v_end = (v_start + kZeroVecsPerBlock < n16)
                             ? (v_start + kZeroVecsPerBlock)
                             : n16;
    uint4 *__restrict__ v16 = reinterpret_cast<uint4 *>(base);
    const uint4 zero16 = make_uint4(0U, 0U, 0U, 0U);
    for (size_t vid = v_start + threadIdx.x; vid < v_end; vid += blockDim.x) {
      v16[vid] = zero16;
    }
    if (v_end == n16) {
      const size_t tail = n16 * 16;
      for (size_t i = tail + threadIdx.x; i < n_bytes; i += blockDim.x) {
        base[i] = 0;
      }
    }
  } else {
    const size_t b_start = local_blk * (kZeroVecsPerBlock * 16);
    const size_t b_end = (b_start + kZeroVecsPerBlock * 16 < n_bytes)
                             ? (b_start + kZeroVecsPerBlock * 16)
                             : n_bytes;
    for (size_t i = b_start + threadIdx.x; i < b_end; i += blockDim.x) {
      base[i] = 0;
    }
  }
}
}  // namespace

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        const T *g_ptr = static_cast<const T *>(gradient->DataPtr());
        T *t_ptr = static_cast<T *>(tensor->DataPtr());
        constexpr int kVec = kOptVecSize<T>;
        constexpr int kBlock = 256;
        if (num_elements >= static_cast<size_t>(kVec) &&
            Is16ByteAligned(g_ptr) && Is16ByteAligned(t_ptr)) {
          const size_t num_vecs = num_elements / kVec;
          const int num_blocks = static_cast<int>(
              std::min<size_t>(CEIL_DIV(num_vecs, kBlock), 65535));
          AccumulateGradVecKernel<T, kVec>
              <<<num_blocks, kBlock, 0, cuda_stream>>>(g_ptr, rate, t_ptr,
                                                       num_elements);
        } else {
          const int num_blocks = static_cast<int>(
              std::min<size_t>(CEIL_DIV(num_elements, kBlock), 65535));
          AccumulateGradKernel<<<num_blocks, kBlock, 0, cuda_stream>>>(
              g_ptr, rate, t_ptr, num_elements);
        }
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    m_data[idx] =
        common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                          common::cuda::Cast<T>(1 - beta1) * grad_data[idx]);
    v_data[idx] = common::cuda::Fma(
        common::cuda::Cast<T>(beta2), v_data[idx],
        common::cuda::Cast<T>(1 - beta2) * grad_data[idx] * grad_data[idx]);

    const float m_hat =
        common::cuda::Cast<float>(m_data[idx]) / bias_correction_m;
    const float v_hat =
        common::cuda::Cast<float>(v_data[idx]) / bias_correction_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>(learning_rate * m_hat *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  size_t num_elements = grad->NumElements();

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
      },
      "CUDA AdamAccumulateGrad");
}

template <typename T>
__global__ void SGDStepKernel(const T *__restrict__ grad_data,
                              T *__restrict__ param_data,
                              T *__restrict__ buf_data, size_t num_elements,
                              float learning_rate, float momentum,
                              float weight_decay, bool nesterov,
                              bool has_momentum_buf) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }

  float p = common::cuda::Cast<float>(param_data[idx]);
  float d_p = common::cuda::Cast<float>(grad_data[idx]);
  if (weight_decay != 0.0f) {
    d_p += weight_decay * p;
  }
  if (momentum != 0.0f) {
    float b = d_p;
    if (has_momentum_buf) {
      b += momentum * common::cuda::Cast<float>(buf_data[idx]);
    }
    buf_data[idx] = common::cuda::Cast<T>(b);
    d_p = nesterov ? (d_p + momentum * b) : b;
  }
  param_data[idx] = common::cuda::Cast<T>(p - learning_rate * d_p);
}

void SGDStep(const std::shared_ptr<Tensor> &grad,
             const std::shared_ptr<Tensor> &param,
             const std::shared_ptr<Tensor> &momentum_buf, float learning_rate,
             float momentum, float weight_decay, bool nesterov,
             bool has_momentum_buf) {
  CHECK_EQ(grad->NumElements(), param->NumElements());
  CHECK(grad->Dtype() == param->Dtype());
  if (momentum != 0.0f) {
    CHECK_NOTNULL(momentum_buf);
    CHECK_EQ(momentum_buf->NumElements(), param->NumElements());
    CHECK(momentum_buf->Dtype() == param->Dtype());
  }

  const size_t num_elements = param->NumElements();
  if (num_elements == 0) {
    return;
  }

  const int threads_per_block = 256;
  const int num_blocks = static_cast<int>(
      (num_elements + threads_per_block - 1) / threads_per_block);

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        SGDStepKernel<T><<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()),
            momentum_buf ? static_cast<T *>(momentum_buf->DataPtr()) : nullptr,
            num_elements, learning_rate, momentum, weight_decay, nesterov,
            has_momentum_buf);
      },
      "CUDA SGDStep");
}

void MultiTensorSGDStep(
    const std::vector<std::shared_ptr<Tensor>> &grads,
    const std::vector<std::shared_ptr<Tensor>> &params,
    const std::vector<std::shared_ptr<Tensor>> &bufs,
    const std::vector<std::shared_ptr<Tensor>> &bf16_shadows,
    float learning_rate, const std::shared_ptr<Tensor> &device_lr,
    float momentum, float weight_decay, bool nesterov, bool has_momentum_buf) {
  CHECK_EQ(grads.size(), params.size());
  const bool has_shadows = !bf16_shadows.empty();
  if (has_shadows) {
    CHECK_EQ(bf16_shadows.size(), params.size());
  }
  if (params.empty()) {
    return;
  }
  const float *lr_dev_ptr =
      device_lr ? static_cast<const float *>(device_lr->DataPtr()) : nullptr;
  auto device = params[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kBlock = 256;
  const size_t total = params.size();
  const size_t chunk_lim = GetSgdChunkLimit();
  for (size_t base = 0; base < total; base += chunk_lim) {
    MultiTensorSgdArgs args{};
    const size_t cnt = std::min<size_t>(chunk_lim, total - base);
    int out_idx = 0;
    int total_blocks = 0;
    bool chunk_has_shadows = false;
    for (size_t i = 0; i < cnt; ++i) {
      const auto &g = grads[base + i];
      const auto &p = params[base + i];
      const size_t numel = p->NumElements();
      if (numel == 0) {
        continue;
      }
      const auto &b = (momentum != 0.0f) ? bufs[base + i] : nullptr;
      const auto &s = has_shadows ? bf16_shadows[base + i] : nullptr;
      args.grads[out_idx] = static_cast<const float *>(g->DataPtr());
      args.params[out_idx] = static_cast<float *>(p->DataPtr());
      args.bufs[out_idx] = b ? static_cast<float *>(b->DataPtr()) : nullptr;
      args.bf16_shadows[out_idx] =
          s ? static_cast<__nv_bfloat16 *>(s->DataPtr()) : nullptr;
      chunk_has_shadows |= (s != nullptr);
      args.numels[out_idx] = numel;
      args.block_offsets[out_idx] = total_blocks;
      const int blks = static_cast<int>(
          std::max<size_t>(1, CEIL_DIV(numel, kSgdVecsPerBlock * 4)));
      total_blocks += blks;
      ++out_idx;
    }
    if (out_idx == 0 || total_blocks == 0) {
      continue;
    }
    args.num_tensors = out_idx;
    args.block_offsets[out_idx] = total_blocks;
    const bool use_v18 = UseSgdV18();
    if (chunk_has_shadows) {
      if (use_v18) {
        MultiTensorSGDStepFP32Kernel<true, true>
            <<<static_cast<unsigned int>(total_blocks), kBlock, 0,
               cuda_stream>>>(args, learning_rate, lr_dev_ptr, momentum,
                              weight_decay, nesterov, has_momentum_buf);
      } else {
        MultiTensorSGDStepFP32Kernel<true, false>
            <<<static_cast<unsigned int>(total_blocks), kBlock, 0,
               cuda_stream>>>(args, learning_rate, lr_dev_ptr, momentum,
                              weight_decay, nesterov, has_momentum_buf);
      }
    } else {
      if (use_v18) {
        MultiTensorSGDStepFP32Kernel<false, true>
            <<<static_cast<unsigned int>(total_blocks), kBlock, 0,
               cuda_stream>>>(args, learning_rate, lr_dev_ptr, momentum,
                              weight_decay, nesterov, has_momentum_buf);
      } else {
        MultiTensorSGDStepFP32Kernel<false, false>
            <<<static_cast<unsigned int>(total_blocks), kBlock, 0,
               cuda_stream>>>(args, learning_rate, lr_dev_ptr, momentum,
                              weight_decay, nesterov, has_momentum_buf);
      }
    }
  }
}

void MultiTensorZero(const std::vector<std::shared_ptr<Tensor>> &tensors) {
  if (tensors.empty()) {
    return;
  }
  auto device = tensors[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kBlock = 256;
  const size_t total = tensors.size();
  for (size_t base = 0; base < total; base += kMultiTensorChunk) {
    MultiTensorZeroArgs args{};
    const size_t cnt =
        std::min<size_t>(static_cast<size_t>(kMultiTensorChunk), total - base);
    int out_idx = 0;
    int total_blocks = 0;
    for (size_t i = 0; i < cnt; ++i) {
      const size_t n_bytes = tensors[base + i]->SizeInBytes();
      if (n_bytes == 0) {
        continue;
      }
      args.ptrs[out_idx] = tensors[base + i]->DataPtr();
      args.bytes[out_idx] = n_bytes;
      args.block_offsets[out_idx] = total_blocks;
      const int blks = static_cast<int>(
          std::max<size_t>(1, CEIL_DIV(n_bytes, kZeroVecsPerBlock * 16)));
      total_blocks += blks;
      ++out_idx;
    }
    if (out_idx == 0 || total_blocks == 0) {
      continue;
    }
    args.num_tensors = out_idx;
    args.block_offsets[out_idx] = total_blocks;
    MultiTensorZeroKernel<<<static_cast<unsigned int>(total_blocks), kBlock, 0,
                            cuda_stream>>>(args);
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDStep)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorSGDStep)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorZero)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
