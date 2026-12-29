#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

__global__ void AccumulateGradFloat4Kernel(const float *__restrict__ grad_ptr,
                                           float rate,
                                           float *__restrict__ tensor_ptr,
                                           size_t num_elements) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 2;
  if (gid < vec_count) {
    float4 t = reinterpret_cast<const float4 *>(tensor_ptr)[gid];
    const float4 g = reinterpret_cast<const float4 *>(grad_ptr)[gid];
    t.x = fmaf(rate, g.x, t.x);
    t.y = fmaf(rate, g.y, t.y);
    t.z = fmaf(rate, g.z, t.z);
    t.w = fmaf(rate, g.w, t.w);
    reinterpret_cast<float4 *>(tensor_ptr)[gid] = t;
  }
  const size_t tail = num_elements & 3U;
  if (gid < tail) {
    const size_t idx = (vec_count << 2) + gid;
    tensor_ptr[idx] = fmaf(rate, grad_ptr[idx], tensor_ptr[idx]);
  }
}

__global__ void AccumulateGradBF16Add1Kernel(
    const __nv_bfloat16 *__restrict__ grad_ptr,
    __nv_bfloat16 *__restrict__ tensor_ptr, size_t num_elements) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 3;
  if (gid < vec_count) {
    uint4 t_raw = reinterpret_cast<const uint4 *>(tensor_ptr)[gid];
    const uint4 g_raw = reinterpret_cast<const uint4 *>(grad_ptr)[gid];
    auto *t_h = reinterpret_cast<__nv_bfloat162 *>(&t_raw);
    const auto *g_h = reinterpret_cast<const __nv_bfloat162 *>(&g_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      t_h[i] = __hadd2(t_h[i], g_h[i]);
#else
      const float2 tf = __bfloat1622float2(t_h[i]);
      const float2 gf = __bfloat1622float2(g_h[i]);
      t_h[i] = __floats2bfloat162_rn(tf.x + gf.x, tf.y + gf.y);
#endif
    }
    reinterpret_cast<uint4 *>(tensor_ptr)[gid] = t_raw;
  }
  const size_t tail = num_elements & 7U;
  if (gid < tail) {
    const size_t idx = (vec_count << 3) + gid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensor_ptr[idx] = __hadd(tensor_ptr[idx], grad_ptr[idx]);
#else
    tensor_ptr[idx] = __float2bfloat16(__bfloat162float(tensor_ptr[idx]) +
                                       __bfloat162float(grad_ptr[idx]));
#endif
  }
}

__global__ void AccumulateGradBF16VecKernel(
    const __nv_bfloat16 *__restrict__ grad_ptr, float rate,
    __nv_bfloat16 *__restrict__ tensor_ptr, size_t num_elements) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 3;
  if (gid < vec_count) {
    uint4 t_raw = reinterpret_cast<const uint4 *>(tensor_ptr)[gid];
    const uint4 g_raw = reinterpret_cast<const uint4 *>(grad_ptr)[gid];
    auto *t_h = reinterpret_cast<__nv_bfloat162 *>(&t_raw);
    const auto *g_h = reinterpret_cast<const __nv_bfloat162 *>(&g_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 tf = __bfloat1622float2(t_h[i]);
      const float2 gf = __bfloat1622float2(g_h[i]);
      t_h[i] =
          __floats2bfloat162_rn(fmaf(rate, gf.x, tf.x), fmaf(rate, gf.y, tf.y));
    }
    reinterpret_cast<uint4 *>(tensor_ptr)[gid] = t_raw;
  }
  const size_t tail = num_elements & 7U;
  if (gid < tail) {
    const size_t idx = (vec_count << 3) + gid;
    tensor_ptr[idx] =
        __float2bfloat16(fmaf(rate, __bfloat162float(grad_ptr[idx]),
                              __bfloat162float(tensor_ptr[idx])));
  }
}

__global__ void AccumulateGradFP16Add1Kernel(
    const __half *__restrict__ grad_ptr, __half *__restrict__ tensor_ptr,
    size_t num_elements) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 3;
  if (gid < vec_count) {
    uint4 t_raw = reinterpret_cast<const uint4 *>(tensor_ptr)[gid];
    const uint4 g_raw = reinterpret_cast<const uint4 *>(grad_ptr)[gid];
    auto *t_h = reinterpret_cast<__half2 *>(&t_raw);
    const auto *g_h = reinterpret_cast<const __half2 *>(&g_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
      t_h[i] = __hadd2(t_h[i], g_h[i]);
#else
      const float2 tf = __half22float2(t_h[i]);
      const float2 gf = __half22float2(g_h[i]);
      t_h[i] = __floats2half2_rn(tf.x + gf.x, tf.y + gf.y);
#endif
    }
    reinterpret_cast<uint4 *>(tensor_ptr)[gid] = t_raw;
  }
  const size_t tail = num_elements & 7U;
  if (gid < tail) {
    const size_t idx = (vec_count << 3) + gid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    tensor_ptr[idx] = __hadd(tensor_ptr[idx], grad_ptr[idx]);
#else
    tensor_ptr[idx] = __float2half(__half2float(tensor_ptr[idx]) +
                                   __half2float(grad_ptr[idx]));
#endif
  }
}

__global__ void AccumulateGradFP16VecKernel(const __half *__restrict__ grad_ptr,
                                            float rate,
                                            __half *__restrict__ tensor_ptr,
                                            size_t num_elements) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 3;
  if (gid < vec_count) {
    uint4 t_raw = reinterpret_cast<const uint4 *>(tensor_ptr)[gid];
    const uint4 g_raw = reinterpret_cast<const uint4 *>(grad_ptr)[gid];
    auto *t_h = reinterpret_cast<__half2 *>(&t_raw);
    const auto *g_h = reinterpret_cast<const __half2 *>(&g_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 tf = __half22float2(t_h[i]);
      const float2 gf = __half22float2(g_h[i]);
      t_h[i] =
          __floats2half2_rn(fmaf(rate, gf.x, tf.x), fmaf(rate, gf.y, tf.y));
    }
    reinterpret_cast<uint4 *>(tensor_ptr)[gid] = t_raw;
  }
  const size_t tail = num_elements & 7U;
  if (gid < tail) {
    const size_t idx = (vec_count << 3) + gid;
    tensor_ptr[idx] = __float2half(
        fmaf(rate, __half2float(grad_ptr[idx]), __half2float(tensor_ptr[idx])));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  constexpr int kThreadsPerBlock = 256;

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const bool aligned =
      ((reinterpret_cast<uintptr_t>(gradient->DataPtr()) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(tensor->DataPtr()) & 15U) == 0U);
  const auto dtype = gradient->Dtype();
  if (aligned && dtype == DataType::kFLOAT32) {
    const size_t vec_count = num_elements >> 2;
    const int num_blocks = static_cast<int>(
        vec_count > 0 ? ((vec_count + kThreadsPerBlock - 1) / kThreadsPerBlock)
                      : 1);
    AccumulateGradFloat4Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                 cuda_stream>>>(
        static_cast<const float *>(gradient->DataPtr()), rate,
        static_cast<float *>(tensor->DataPtr()), num_elements);
    return;
  }
  if (aligned && dtype == DataType::kBFLOAT16) {
    const size_t vec_count = num_elements >> 3;
    const int num_blocks = static_cast<int>(
        vec_count > 0 ? ((vec_count + kThreadsPerBlock - 1) / kThreadsPerBlock)
                      : 1);
    if (rate == 1.0f) {
      AccumulateGradBF16Add1Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                     cuda_stream>>>(
          static_cast<const __nv_bfloat16 *>(gradient->DataPtr()),
          static_cast<__nv_bfloat16 *>(tensor->DataPtr()), num_elements);
    } else {
      AccumulateGradBF16VecKernel<<<num_blocks, kThreadsPerBlock, 0,
                                    cuda_stream>>>(
          static_cast<const __nv_bfloat16 *>(gradient->DataPtr()), rate,
          static_cast<__nv_bfloat16 *>(tensor->DataPtr()), num_elements);
    }
    return;
  }
  if (aligned && dtype == DataType::kFLOAT16) {
    const size_t vec_count = num_elements >> 3;
    const int num_blocks = static_cast<int>(
        vec_count > 0 ? ((vec_count + kThreadsPerBlock - 1) / kThreadsPerBlock)
                      : 1);
    if (rate == 1.0f) {
      AccumulateGradFP16Add1Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                     cuda_stream>>>(
          static_cast<const __half *>(gradient->DataPtr()),
          static_cast<__half *>(tensor->DataPtr()), num_elements);
    } else {
      AccumulateGradFP16VecKernel<<<num_blocks, kThreadsPerBlock, 0,
                                    cuda_stream>>>(
          static_cast<const __half *>(gradient->DataPtr()), rate,
          static_cast<__half *>(tensor->DataPtr()), num_elements);
    }
    return;
  }

  const int num_blocks = static_cast<int>(
      (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AccumulateGradKernel<<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__global__ void SgdAccumulateGradKernel(const T *__restrict__ grad_data,
                                        T *__restrict__ param_data,
                                        T *__restrict__ buf_data,
                                        size_t num_elements,
                                        float learning_rate, float momentum,
                                        float weight_decay) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float p = common::cuda::Cast<float>(param_data[idx]);
    float d_p = common::cuda::Cast<float>(grad_data[idx]);
    if (weight_decay != 0.0f) {
      d_p = fmaf(weight_decay, p, d_p);
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float b = fmaf(momentum, common::cuda::Cast<float>(buf_data[idx]), d_p);
      buf_data[idx] = common::cuda::Cast<T>(b);
      d_p = b;
    }
    param_data[idx] = common::cuda::Cast<T>(fmaf(-learning_rate, d_p, p));
  }
}

__global__ void SgdAccumulateGradFloat4Kernel(
    const float *__restrict__ grad_data, float *__restrict__ param_data,
    float *__restrict__ buf_data, size_t num_elements, float learning_rate,
    float momentum, float weight_decay) {
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_count = num_elements >> 2;
  if (gid < vec_count) {
    float4 p = reinterpret_cast<const float4 *>(param_data)[gid];
    float4 g = reinterpret_cast<const float4 *>(grad_data)[gid];
    if (weight_decay != 0.0f) {
      g.x = fmaf(weight_decay, p.x, g.x);
      g.y = fmaf(weight_decay, p.y, g.y);
      g.z = fmaf(weight_decay, p.z, g.z);
      g.w = fmaf(weight_decay, p.w, g.w);
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float4 b = reinterpret_cast<const float4 *>(buf_data)[gid];
      b.x = fmaf(momentum, b.x, g.x);
      b.y = fmaf(momentum, b.y, g.y);
      b.z = fmaf(momentum, b.z, g.z);
      b.w = fmaf(momentum, b.w, g.w);
      reinterpret_cast<float4 *>(buf_data)[gid] = b;
      g = b;
    }
    p.x = fmaf(-learning_rate, g.x, p.x);
    p.y = fmaf(-learning_rate, g.y, p.y);
    p.z = fmaf(-learning_rate, g.z, p.z);
    p.w = fmaf(-learning_rate, g.w, p.w);
    reinterpret_cast<float4 *>(param_data)[gid] = p;
  }
  const size_t tail = num_elements & 3U;
  if (gid < tail) {
    const size_t idx = (vec_count << 2) + gid;
    float p = param_data[idx];
    float d_p = grad_data[idx];
    if (weight_decay != 0.0f) {
      d_p = fmaf(weight_decay, p, d_p);
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float b = fmaf(momentum, buf_data[idx], d_p);
      buf_data[idx] = b;
      d_p = b;
    }
    param_data[idx] = fmaf(-learning_rate, d_p, p);
  }
}

void SgdAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buf,
                       float learning_rate, float momentum,
                       float weight_decay) {
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  constexpr int kThreadsPerBlock = 256;

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (param->Dtype() == DataType::kFLOAT32 &&
      ((reinterpret_cast<uintptr_t>(grad->DataPtr()) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(param->DataPtr()) & 15U) == 0U) &&
      (momentum_buf == nullptr ||
       ((reinterpret_cast<uintptr_t>(momentum_buf->DataPtr()) & 15U) == 0U))) {
    const size_t vec_count = num_elements >> 2;
    const int num_blocks = static_cast<int>(
        vec_count > 0 ? ((vec_count + kThreadsPerBlock - 1) / kThreadsPerBlock)
                      : 1);
    SgdAccumulateGradFloat4Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                    cuda_stream>>>(
        static_cast<const float *>(grad->DataPtr()),
        static_cast<float *>(param->DataPtr()),
        momentum_buf ? static_cast<float *>(momentum_buf->DataPtr()) : nullptr,
        num_elements, learning_rate, momentum, weight_decay);
    return;
  }

  const int num_blocks = static_cast<int>(
      (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        SgdAccumulateGradKernel<<<num_blocks, kThreadsPerBlock, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()),
            momentum_buf ? static_cast<T *>(momentum_buf->DataPtr()) : nullptr,
            num_elements, learning_rate, momentum, weight_decay);
      },
      "CUDA SgdAccumulateGrad");
}

namespace {
constexpr int kMaxSgdMultiTensorChunk = 64;

struct SgdMultiTensorChunk {
  const float *grads[kMaxSgdMultiTensorChunk];
  float *params[kMaxSgdMultiTensorChunk];
  float *bufs[kMaxSgdMultiTensorChunk];
  uint32_t numels[kMaxSgdMultiTensorChunk];
  uint32_t block_offsets[kMaxSgdMultiTensorChunk + 1];
  int count;
};

__global__ void SgdMultiTensorFloat4Kernel(SgdMultiTensorChunk chunk,
                                           float learning_rate, float momentum,
                                           float weight_decay) {
  const uint32_t bid = blockIdx.x;
  int lo = 0;
  int hi = chunk.count - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (chunk.block_offsets[mid] <= bid) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int t = lo;
  const uint32_t local_bid = bid - chunk.block_offsets[t];
  const uint32_t gid = local_bid * blockDim.x + threadIdx.x;

  const uint32_t num_elements = chunk.numels[t];
  const float *__restrict__ grad_data = chunk.grads[t];
  float *__restrict__ param_data = chunk.params[t];
  float *__restrict__ buf_data = chunk.bufs[t];

  const uint32_t vec_count = num_elements >> 2;
  if (gid < vec_count) {
    float4 p = reinterpret_cast<const float4 *>(param_data)[gid];
    float4 g = reinterpret_cast<const float4 *>(grad_data)[gid];
    if (weight_decay != 0.0f) {
      g.x = fmaf(weight_decay, p.x, g.x);
      g.y = fmaf(weight_decay, p.y, g.y);
      g.z = fmaf(weight_decay, p.z, g.z);
      g.w = fmaf(weight_decay, p.w, g.w);
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float4 b = reinterpret_cast<const float4 *>(buf_data)[gid];
      b.x = fmaf(momentum, b.x, g.x);
      b.y = fmaf(momentum, b.y, g.y);
      b.z = fmaf(momentum, b.z, g.z);
      b.w = fmaf(momentum, b.w, g.w);
      reinterpret_cast<float4 *>(buf_data)[gid] = b;
      g = b;
    }
    p.x = fmaf(-learning_rate, g.x, p.x);
    p.y = fmaf(-learning_rate, g.y, p.y);
    p.z = fmaf(-learning_rate, g.z, p.z);
    p.w = fmaf(-learning_rate, g.w, p.w);
    reinterpret_cast<float4 *>(param_data)[gid] = p;
  }
  const uint32_t tail = num_elements & 3U;
  if (gid < tail) {
    const uint32_t idx = (vec_count << 2) + gid;
    float p = param_data[idx];
    float d_p = grad_data[idx];
    if (weight_decay != 0.0f) {
      d_p = fmaf(weight_decay, p, d_p);
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float b = fmaf(momentum, buf_data[idx], d_p);
      buf_data[idx] = b;
      d_p = b;
    }
    param_data[idx] = fmaf(-learning_rate, d_p, p);
  }
}
}  // namespace

void SgdAccumulateGradMultiTensor(
    const std::vector<std::shared_ptr<Tensor>> &grads,
    const std::vector<std::shared_ptr<Tensor>> &params,
    const std::vector<std::shared_ptr<Tensor>> &momentum_bufs,
    float learning_rate, float momentum, float weight_decay) {
  if (params.empty()) {
    return;
  }
  constexpr uint32_t kThreadsPerBlock = 256;
  const auto device = params[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const bool has_bufs = (momentum != 0.0f && !momentum_bufs.empty());
  SgdMultiTensorChunk chunk{};
  chunk.count = 0;
  chunk.block_offsets[0] = 0;

  auto flush_chunk = [&]() {
    if (chunk.count == 0) {
      return;
    }
    const uint32_t total_blocks = chunk.block_offsets[chunk.count];
    SgdMultiTensorFloat4Kernel<<<total_blocks, kThreadsPerBlock, 0,
                                 cuda_stream>>>(chunk, learning_rate, momentum,
                                                weight_decay);
    chunk.count = 0;
    chunk.block_offsets[0] = 0;
  };

  for (size_t i = 0; i < params.size(); ++i) {
    const auto &g = grads[i];
    const auto &p = params[i];
    const std::shared_ptr<Tensor> b = has_bufs ? momentum_bufs[i] : nullptr;
    const size_t numel = g->NumElements();
    if (numel == 0) {
      continue;
    }
    const bool aligned =
        (numel <= std::numeric_limits<uint32_t>::max()) &&
        ((reinterpret_cast<uintptr_t>(g->DataPtr()) & 15U) == 0U) &&
        ((reinterpret_cast<uintptr_t>(p->DataPtr()) & 15U) == 0U) &&
        (b == nullptr ||
         ((reinterpret_cast<uintptr_t>(b->DataPtr()) & 15U) == 0U));
    if (!aligned) {
      SgdAccumulateGrad(g, p, b, learning_rate, momentum, weight_decay);
      continue;
    }
    const uint32_t vec_count = static_cast<uint32_t>(numel >> 2);
    const uint32_t blocks =
        vec_count > 0 ? ((vec_count + kThreadsPerBlock - 1) / kThreadsPerBlock)
                      : 1U;
    if (chunk.count == kMaxSgdMultiTensorChunk) {
      flush_chunk();
    }
    const int idx = chunk.count;
    chunk.grads[idx] = static_cast<const float *>(g->DataPtr());
    chunk.params[idx] = static_cast<float *>(p->DataPtr());
    chunk.bufs[idx] = b ? static_cast<float *>(b->DataPtr()) : nullptr;
    chunk.numels[idx] = static_cast<uint32_t>(numel);
    chunk.block_offsets[idx + 1] = chunk.block_offsets[idx] + blocks;
    chunk.count = idx + 1;
  }
  flush_chunk();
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
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SgdAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SgdAccumulateGradMultiTensor)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
