#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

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
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

__global__ void AccumulateGradFloat4Kernel(const float *__restrict__ grad_ptr,
                                           float rate,
                                           float *__restrict__ tensor_ptr,
                                           size_t num_elements) {
  const size_t num_vecs = num_elements >> 2;
  const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vid < num_vecs) {
    const float4 g = reinterpret_cast<const float4 *>(grad_ptr)[vid];
    float4 t = reinterpret_cast<float4 *>(tensor_ptr)[vid];
    t.x += g.x * rate;
    t.y += g.y * rate;
    t.z += g.z * rate;
    t.w += g.w * rate;
    reinterpret_cast<float4 *>(tensor_ptr)[vid] = t;
  }
  const size_t tail = num_vecs << 2;
  if (vid < num_elements - tail) {
    const size_t idx = tail + vid;
    tensor_ptr[idx] += grad_ptr[idx] * rate;
  }
}

template <typename T16>
__global__ void AccumulateGradLow16Vec8Kernel(const T16 *__restrict__ grad_ptr,
                                              float rate,
                                              T16 *__restrict__ tensor_ptr,
                                              size_t num_elements) {
  const size_t n8 = num_elements >> 3;
  const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vid < n8) {
    const uint4 gv = reinterpret_cast<const uint4 *>(grad_ptr)[vid];
    uint4 tv = reinterpret_cast<const uint4 *>(tensor_ptr)[vid];
    auto accum_pair = [rate](unsigned int gbits, unsigned int tbits) {
      if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
        float2 g = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&gbits));
        float2 t = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&tbits));
        __nv_bfloat162 r = __float22bfloat162_rn(
            make_float2(fmaf(g.x, rate, t.x), fmaf(g.y, rate, t.y)));
        return *reinterpret_cast<unsigned int *>(&r);
      } else {
        float2 g = __half22float2(*reinterpret_cast<const __half2 *>(&gbits));
        float2 t = __half22float2(*reinterpret_cast<const __half2 *>(&tbits));
        __half2 r = __float22half2_rn(
            make_float2(fmaf(g.x, rate, t.x), fmaf(g.y, rate, t.y)));
        return *reinterpret_cast<unsigned int *>(&r);
      }
    };
    tv.x = accum_pair(gv.x, tv.x);
    tv.y = accum_pair(gv.y, tv.y);
    tv.z = accum_pair(gv.z, tv.z);
    tv.w = accum_pair(gv.w, tv.w);
    reinterpret_cast<uint4 *>(tensor_ptr)[vid] = tv;
  }
  const size_t tail = n8 << 3;
  if (vid < num_elements - tail) {
    const size_t idx = tail + vid;
    const float g = common::cuda::Cast<float>(grad_ptr[idx]);
    const float t = common::cuda::Cast<float>(tensor_ptr[idx]);
    tensor_ptr[idx] = common::cuda::Cast<T16>(fmaf(g, rate, t));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  CHECK(gradient->GetDevice() == tensor->GetDevice());
  CHECK(gradient->Dims() == tensor->Dims());
  CHECK(gradient->Dtype() == tensor->Dtype());
  CHECK_EQ(gradient->is_nhwc(), tensor->is_nhwc());
  if (gradient->NumElements() == 0) return;
  size_t num_elements = gradient->NumElements();

  int threads_per_block = 256;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (gradient->Dtype() == DataType::kFLOAT32 && num_elements >= 4 &&
      (reinterpret_cast<uintptr_t>(gradient->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(tensor->DataPtr()) & 15) == 0) {
    const size_t num_vecs = num_elements >> 2;
    const int num_blocks = static_cast<int>((num_vecs + threads_per_block - 1) /
                                            threads_per_block);
    AccumulateGradFloat4Kernel<<<num_blocks, threads_per_block, 0,
                                 cuda_stream>>>(
        static_cast<const float *>(gradient->DataPtr()), rate,
        static_cast<float *>(tensor->DataPtr()), num_elements);
    return;
  }
  if ((gradient->Dtype() == DataType::kBFLOAT16 ||
       gradient->Dtype() == DataType::kFLOAT16) &&
      gradient->Dtype() == tensor->Dtype() && num_elements >= 8 &&
      (reinterpret_cast<uintptr_t>(gradient->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(tensor->DataPtr()) & 15) == 0) {
    const size_t num_vecs = num_elements >> 3;
    const int num_blocks = static_cast<int>((num_vecs + threads_per_block - 1) /
                                            threads_per_block);
    if (gradient->Dtype() == DataType::kBFLOAT16) {
      AccumulateGradLow16Vec8Kernel<__nv_bfloat16>
          <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<const __nv_bfloat16 *>(gradient->DataPtr()), rate,
              static_cast<__nv_bfloat16 *>(tensor->DataPtr()), num_elements);
    } else {
      AccumulateGradLow16Vec8Kernel<__half>
          <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<const __half *>(gradient->DataPtr()), rate,
              static_cast<__half *>(tensor->DataPtr()), num_elements);
    }
    return;
  }

  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        AccumulateGradKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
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
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
