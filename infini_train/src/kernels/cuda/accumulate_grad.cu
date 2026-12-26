#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gradient_update.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {

// Preserve the FP32 learning rate and round only the updated parameter,
// in both dense and strided SGD.
template <typename T>
__device__ __forceinline__ T AddScaledGradient(T parameter, T gradient,
                                               float rate) {
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  return common::cuda::Cast<T>(common::cuda::Fma(
      common::cuda::Cast<Acc>(gradient), static_cast<Acc>(rate),
      common::cuda::Cast<Acc>(parameter)));
}

template <typename T>
__global__ void AccumulateGradKernel(const T* grad_ptr, float rate,
                                     T* tensor_ptr, size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] = AddScaledGradient(tensor_ptr[idx], grad_ptr[idx], rate);
  }
}

// Load each vector before its store so self-accumulation uses the old values.
__global__ void AccumulateGradFloat4Kernel(const float* grad, float rate,
                                           float* param, size_t count) {
  const size_t vec = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec < count / 4) {
    const float4 g = reinterpret_cast<const float4*>(grad)[vec];
    float4 p = reinterpret_cast<const float4*>(param)[vec];
    p.x += common::cuda::Mul(g.x, rate);
    p.y += common::cuda::Mul(g.y, rate);
    p.z += common::cuda::Mul(g.z, rate);
    p.w += common::cuda::Mul(g.w, rate);
    reinterpret_cast<float4*>(param)[vec] = p;
  }
  if (vec < count % 4) {
    const size_t tail = count - count % 4 + vec;
    param[tail] += common::cuda::Mul(grad[tail], rate);
  }
}

template <typename T>
__global__ void AccumulateStridedKernel(
    const T* grad, float rate, T* parameter, size_t count,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout layout) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int64_t src, dst;
    CudaOffsets2(i, layout.ndim, layout.out_strides, layout.a_strides,
                 layout.b_strides, src, dst);
    parameter[dst] = AddScaledGradient(parameter[dst], grad[src], rate);
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor>& gradient, float rate,
                    const std::shared_ptr<Tensor>& tensor) {
  const auto source = detail::PrepareGradientUpdate(gradient, tensor);
  size_t num_elements = gradient->NumElements();
  if (!num_elements) return;

  int threads_per_block = 256;
  const size_t num_blocks = (num_elements - 1) / threads_per_block + 1;

  auto device = tensor->GetDevice();
  const auto& cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream*>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        if (!source->IsContiguous() || !tensor->IsContiguous()) {
          auto layout = MakeCudaBinaryLayout(tensor->Dims(), source->Strides(),
                                             tensor->Strides());
          const auto blocks = std::min<size_t>(num_blocks, 65535);
          AccumulateStridedKernel<<<blocks, threads_per_block, 0,
                                    cuda_stream>>>(
              static_cast<const T*>(source->DataPtr()), rate,
              static_cast<T*>(tensor->DataPtr()), num_elements, layout);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        if constexpr (std::is_same_v<T, float>) {
          if (num_elements >= 4 &&
              reinterpret_cast<uintptr_t>(source->DataPtr()) %
                      alignof(float4) ==
                  0 &&
              reinterpret_cast<uintptr_t>(tensor->DataPtr()) %
                      alignof(float4) ==
                  0) {
            const int blocks = CheckedInt32Size(
                (num_elements / 4 + threads_per_block - 1) / threads_per_block,
                "CUDA AccumulateGradFloat4 blocks");
            AccumulateGradFloat4Kernel<<<blocks, threads_per_block, 0,
                                         cuda_stream>>>(
                static_cast<const float*>(source->DataPtr()), rate,
                static_cast<float*>(tensor->DataPtr()), num_elements);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
        const int blocks =
            CheckedInt32Size(num_blocks, "CUDA AccumulateGrad blocks");
        AccumulateGradKernel<<<blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T*>(source->DataPtr()), rate,
            static_cast<T*>(tensor->DataPtr()), num_elements);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__device__ __forceinline__ void AdamStepUpstream(
    T grad, T& param, T& m, T& v, float learning_rate, float beta1, float beta2,
    float eps, float bias_correction_m, float bias_correction_v) {
  m = common::cuda::Fma(common::cuda::Cast<T>(beta1), m,
                        common::cuda::Cast<T>(1 - beta1) * grad);
  v = common::cuda::Fma(common::cuda::Cast<T>(beta2), v,
                        common::cuda::Cast<T>(1 - beta2) * grad * grad);

  const float m_hat = common::cuda::Cast<float>(m) / bias_correction_m;
  const float v_hat = common::cuda::Cast<float>(v) / bias_correction_v;

  param = common::cuda::Sub(
      param, common::cuda::Cast<T>(learning_rate * m_hat *
                                   __frcp_rn(__fsqrt_rn(v_hat) + eps)));
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T* grad_data, T* param_data,
                                         size_t num_elements, T* m_data,
                                         T* v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    AdamStepUpstream(grad_data[idx], param_data[idx], m_data[idx], v_data[idx],
                     learning_rate, beta1, beta2, eps, bias_correction_m,
                     bias_correction_v);
  }
}

template <typename T>
__global__ void AdamStridedKernel(
    const T* g, T* p, T* m, T* v, size_t count,
    const INFINITRAIN_GRID_CONSTANT CudaTernaryLayout targets,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout src, float lr, float b1,
    float b2, float eps, float bc1, float bc2) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int64_t pi, mi, vi;
    CudaOffsets3(i, targets.ndim, targets.out_strides, targets.a_strides,
                 targets.b_strides, targets.c_strides, pi, mi, vi);
    const auto gi = CudaOffset(i, src.ndim, src.out_strides, src.in_strides);
    AdamStepUpstream(g[gi], p[pi], m[mi], v[vi], lr, b1, b2, eps, bc1, bc2);
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor>& grad,
                        const std::shared_ptr<Tensor>& param,
                        const std::shared_ptr<Tensor>& m,
                        const std::shared_ptr<Tensor>& v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const auto source = detail::PrepareAdamUpdate(grad, param, m, v);
  size_t num_elements = grad->NumElements();
  if (!num_elements) return;

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  int threads_per_block = 256;
  const size_t num_blocks = (num_elements - 1) / threads_per_block + 1;

  auto device = grad->GetDevice();
  const auto& cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream*>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        if (!source->IsContiguous() || !param->IsContiguous() ||
            !m->IsContiguous() || !v->IsContiguous()) {
          auto targets = MakeCudaTernaryLayout(param->Dims(), param->Strides(),
                                               m->Strides(), v->Strides());
          auto src = MakeCudaUnaryLayout(source->Dims(), source->Strides());
          const auto blocks = std::min<size_t>(num_blocks, 65535);
          AdamStridedKernel<<<blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<const T*>(source->DataPtr()),
              static_cast<T*>(param->DataPtr()), static_cast<T*>(m->DataPtr()),
              static_cast<T*>(v->DataPtr()), num_elements, targets, src,
              learning_rate, beta1, beta2, eps, bias_correction_m,
              bias_correction_v);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        const int blocks =
            CheckedInt32Size(num_blocks, "CUDA AdamAccumulateGrad blocks");
        AdamAccumulateGradKernel<<<blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T*>(source->DataPtr()),
            static_cast<T*>(param->DataPtr()), num_elements,
            static_cast<T*>(m->DataPtr()), static_cast<T*>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AdamAccumulateGrad");
}

REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, AccumulateGrad,
    infini_train::kernels::cuda::AccumulateGrad,
    infini_train::DtypeCapabilities(
        true, infini_train::AllowedDtypes<INFINI_ALL_FLOATING_TYPES>(),
        infini_train::MutatedArgs<2>()))
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, AdamAccumulateGrad,
    infini_train::kernels::cuda::AdamAccumulateGrad,
    infini_train::DtypeCapabilities(
        true, infini_train::AllowedDtypes<INFINI_ALL_FLOATING_TYPES>(),
        infini_train::MutatedArgs<1, 2, 3>()))

}  // namespace infini_train::kernels::cuda
