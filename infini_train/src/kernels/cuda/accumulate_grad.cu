#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

__global__ void AccumulateGradFloat4Kernel(const float *__restrict__ grad_ptr,
                                           float rate,
                                           float *__restrict__ tensor_ptr,
                                           size_t num_elements) {
  const size_t num_vecs = num_elements / 4;
  const auto *g4 = reinterpret_cast<const float4 *>(grad_ptr);
  auto *t4 = reinterpret_cast<float4 *>(tensor_ptr);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const float4 g = g4[i];
    float4 t = t4[i];
    t.x += g.x * rate;
    t.y += g.y * rate;
    t.z += g.z * rate;
    t.w += g.w * rate;
    t4[i] = t;
  }
  const size_t tail_start = num_vecs * 4;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] += grad_ptr[idx] * rate;
  }
}

struct __align__(16) Bf16Vec8 { nv_bfloat16 v[8]; };

__global__ void AccumulateGradBf16Vec8Kernel(
    const nv_bfloat16 *__restrict__ grad_ptr, float rate,
    nv_bfloat16 *__restrict__ tensor_ptr, size_t num_elements) {
  const nv_bfloat16 rate_bf16 = common::cuda::Cast<nv_bfloat16>(rate);
  const size_t num_vecs = num_elements / 8;
  const auto *g8 = reinterpret_cast<const Bf16Vec8 *>(grad_ptr);
  auto *t8 = reinterpret_cast<Bf16Vec8 *>(tensor_ptr);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const Bf16Vec8 g = g8[i];
    Bf16Vec8 t = t8[i];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      t.v[k] += common::cuda::Mul(g.v[k], rate_bf16);
    }
    t8[i] = t;
  }
  const size_t tail_start = num_vecs * 8;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_bf16);
  }
}

template <typename T>
__global__ void AccumulateGradKernel(const T *__restrict__ grad_ptr, float rate,
                                     T *__restrict__ tensor_ptr,
                                     size_t num_elements) {
  const T rate_cast = common::cuda::Cast<T>(rate);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_cast);
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  constexpr int kThreads = 256;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType dtype = gradient->Dtype();
  if (dtype == DataType::kFLOAT32 && num_elements >= 4 &&
      ((reinterpret_cast<uintptr_t>(gradient->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(tensor->DataPtr()) & 15) == 0)) {
    const size_t num_vecs = num_elements / 4;
    const int num_blocks = static_cast<int>(
        std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
    AccumulateGradFloat4Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(gradient->DataPtr()), rate,
        static_cast<float *>(tensor->DataPtr()), num_elements);
    return;
  }
  if (dtype == DataType::kBFLOAT16 && num_elements >= 8 &&
      ((reinterpret_cast<uintptr_t>(gradient->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(tensor->DataPtr()) & 15) == 0)) {
    const size_t num_vecs = num_elements / 8;
    const int num_blocks = static_cast<int>(
        std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
    AccumulateGradBf16Vec8Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const nv_bfloat16 *>(gradient->DataPtr()), rate,
        static_cast<nv_bfloat16 *>(tensor->DataPtr()), num_elements);
    return;
  }

  const int num_blocks = static_cast<int>(
      std::min<size_t>((num_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AccumulateGradKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

__device__ __forceinline__ void AdamUpdateFloat(
    float g, float &p, float &m, float &v, float learning_rate, float beta1,
    float beta2, float one_minus_beta1, float one_minus_beta2, float eps,
    float bias_correction_m, float bias_correction_v) {
  m = common::cuda::Fma(beta1, m, one_minus_beta1 * g);
  v = common::cuda::Fma(beta2, v, one_minus_beta2 * g * g);
  const float m_hat = m / bias_correction_m;
  const float v_hat = v / bias_correction_v;
  p = common::cuda::Sub(
      p, learning_rate * m_hat * __frcp_rn(__fsqrt_rn(v_hat) + eps));
}

__device__ __forceinline__ bool AdamAllPositiveZero(float4 a) {
  return (__float_as_uint(a.x) | __float_as_uint(a.y) | __float_as_uint(a.z) |
          __float_as_uint(a.w)) == 0u;
}

__device__ __forceinline__ bool AdamNormal(float x) {
  // An arithmetic comparison may itself flush subnormals to zero.
  const unsigned exponent = (__float_as_uint(x) >> 23) & 0xffu;
  return exponent != 0 && exponent != 0xffu;
}

__global__ void AdamAccumulateGradFloat4Kernel(
    const float *__restrict__ grad_data, float *__restrict__ param_data,
    size_t num_elements, float *__restrict__ m_data, float *__restrict__ v_data,
    float learning_rate, float beta1, float beta2, float eps,
    float bias_correction_m, float bias_correction_v, bool can_skip_idle) {
  const float one_minus_beta1 = 1.0f - beta1;
  const float one_minus_beta2 = 1.0f - beta2;
  const size_t num_vecs = num_elements / 4;
  const auto *g4 = reinterpret_cast<const float4 *>(grad_data);
  auto *p4 = reinterpret_cast<float4 *>(param_data);
  auto *m4 = reinterpret_cast<float4 *>(m_data);
  auto *v4 = reinterpret_cast<float4 *>(v_data);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const float4 g = g4[i];
    float4 p = p4[i];
    float4 m = m4[i];
    float4 v = v4[i];
    // For positive normal factors, all-+0 gradients and moments give
    // m'=v'=+0 and p'=p-0. Keep the regular update for zero, subnormal
    // and exceptional parameters so signed zeros and FTZ remain exact.
    if (can_skip_idle && AdamAllPositiveZero(g) && AdamAllPositiveZero(m) &&
        AdamAllPositiveZero(v) && AdamNormal(p.x) && AdamNormal(p.y) &&
        AdamNormal(p.z) && AdamNormal(p.w)) {
      continue;
    }
    AdamUpdateFloat(g.x, p.x, m.x, v.x, learning_rate, beta1, beta2,
                    one_minus_beta1, one_minus_beta2, eps, bias_correction_m,
                    bias_correction_v);
    AdamUpdateFloat(g.y, p.y, m.y, v.y, learning_rate, beta1, beta2,
                    one_minus_beta1, one_minus_beta2, eps, bias_correction_m,
                    bias_correction_v);
    AdamUpdateFloat(g.z, p.z, m.z, v.z, learning_rate, beta1, beta2,
                    one_minus_beta1, one_minus_beta2, eps, bias_correction_m,
                    bias_correction_v);
    AdamUpdateFloat(g.w, p.w, m.w, v.w, learning_rate, beta1, beta2,
                    one_minus_beta1, one_minus_beta2, eps, bias_correction_m,
                    bias_correction_v);
    m4[i] = m;
    v4[i] = v;
    p4[i] = p;
  }
  const size_t tail_start = num_vecs * 4;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float p = param_data[idx];
    float m = m_data[idx];
    float v = v_data[idx];
    AdamUpdateFloat(grad_data[idx], p, m, v, learning_rate, beta1, beta2,
                    one_minus_beta1, one_minus_beta2, eps, bias_correction_m,
                    bias_correction_v);
    m_data[idx] = m;
    v_data[idx] = v;
    param_data[idx] = p;
  }
}

template <typename T>
__global__ void AdamAccumulateGradKernel(
    const T *__restrict__ grad_data, T *__restrict__ param_data,
    size_t num_elements, T *__restrict__ m_data, T *__restrict__ v_data,
    float learning_rate, float beta1, float beta2, float eps,
    const float bias_correction_m, const float bias_correction_v) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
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
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  constexpr int kThreads = 256;
  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType dtype = grad->Dtype();
  if (dtype == DataType::kFLOAT32 && num_elements >= 4 &&
      ((reinterpret_cast<uintptr_t>(grad->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(param->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(m->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(v->DataPtr()) & 15) == 0)) {
    const size_t num_vecs = num_elements / 4;
    const int num_blocks = static_cast<int>(
        std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
    const auto positive_normal = [](float x) {
      return x > 0.f && std::isnormal(x);
    };
    const bool can_skip_idle =
        positive_normal(learning_rate) && positive_normal(beta1) &&
        beta1 < 1.f && positive_normal(beta2) && beta2 < 1.f &&
        positive_normal(eps) && positive_normal(bias_correction_m) &&
        positive_normal(bias_correction_v);
    AdamAccumulateGradFloat4Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(grad->DataPtr()),
        static_cast<float *>(param->DataPtr()), num_elements,
        static_cast<float *>(m->DataPtr()), static_cast<float *>(v->DataPtr()),
        learning_rate, beta1, beta2, eps, bias_correction_m, bias_correction_v,
        can_skip_idle);
    return;
  }

  const int num_blocks = static_cast<int>(
      std::min<size_t>((num_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AdamAccumulateGradKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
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
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
