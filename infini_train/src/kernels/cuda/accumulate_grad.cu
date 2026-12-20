#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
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

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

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
template <typename T>
__global__ void SGDAccumulateGradKernel(const T *grad_data, T *param_data,
                                        T *momentum_data, size_t num_elements,
                                        float learning_rate, float momentum,
                                        float weight_decay,
                                        bool has_momentum_buffer) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float direction = common::cuda::Cast<float>(grad_data[idx]);
    float param_val = common::cuda::Cast<float>(param_data[idx]);
    if (weight_decay != 0.0f) {
      direction += weight_decay * param_val;
    }
    if (momentum != 0.0f) {
      if (has_momentum_buffer) {
        direction = momentum * common::cuda::Cast<float>(momentum_data[idx]) +
                    direction;
      }
      momentum_data[idx] = common::cuda::Cast<T>(direction);
    }
    param_data[idx] =
        common::cuda::Cast<T>(param_val - learning_rate * direction);
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       bool has_momentum_buffer) {
  CHECK(grad != nullptr);
  CHECK(param != nullptr);
  const size_t num_elements = grad->NumElements();
  CHECK_EQ(param->NumElements(), num_elements);
  CHECK(grad->Dtype() == param->Dtype());
  if (momentum != 0.0f) {
    CHECK(momentum_buffer != nullptr);
    CHECK_EQ(momentum_buffer->NumElements(), num_elements);
    CHECK(momentum_buffer->Dtype() == param->Dtype());
  }
  if (num_elements == 0) {
    return;
  }

  const size_t threads_per_block = common::cuda::ChooseBlockSize(num_elements);
  const size_t num_blocks =
      (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        T *buf_ptr = momentum != 0.0f
                         ? static_cast<T *>(momentum_buffer->DataPtr())
                         : nullptr;
        SGDAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), buf_ptr, num_elements,
            learning_rate, momentum, weight_decay, has_momentum_buffer);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA SGDAccumulateGrad");
}

__global__ void SGDAccumulateGradMultiTensorFp32Kernel(
    const uint64_t *__restrict__ meta, size_t num_chunks, float learning_rate,
    float momentum, float weight_decay, bool has_momentum_buffer) {
  const size_t chunk_idx = blockIdx.x;
  if (chunk_idx >= num_chunks) {
    return;
  }
  const auto *grad_data = reinterpret_cast<const float *>(
      static_cast<uintptr_t>(meta[chunk_idx * 4 + 0]));
  auto *param_data = reinterpret_cast<float *>(
      static_cast<uintptr_t>(meta[chunk_idx * 4 + 1]));
  auto *momentum_data = reinterpret_cast<float *>(
      static_cast<uintptr_t>(meta[chunk_idx * 4 + 2]));
  const size_t num_elements = static_cast<size_t>(meta[chunk_idx * 4 + 3]);

  for (size_t idx = threadIdx.x; idx < num_elements; idx += blockDim.x) {
    float direction = grad_data[idx];
    const float param_val = param_data[idx];
    if (weight_decay != 0.0f) {
      direction += weight_decay * param_val;
    }
    if (momentum != 0.0f) {
      if (has_momentum_buffer) {
        direction = momentum * momentum_data[idx] + direction;
      }
      momentum_data[idx] = direction;
    }
    param_data[idx] = param_val - learning_rate * direction;
  }
}

void SGDAccumulateGradMultiTensor(const std::shared_ptr<Tensor> &meta,
                                  size_t num_chunks, float learning_rate,
                                  float momentum, float weight_decay,
                                  bool has_momentum_buffer) {
  if (num_chunks == 0) {
    return;
  }
  CHECK(meta != nullptr);
  const auto device = meta->GetDevice();
  core::DeviceGuard guard(device);
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  SGDAccumulateGradMultiTensorFp32Kernel<<<
      static_cast<unsigned int>(num_chunks), kThreads, 0, cuda_stream>>>(
      static_cast<const uint64_t *>(meta->DataPtr()), num_chunks, learning_rate,
      momentum, weight_decay, has_momentum_buffer);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradMultiTensor)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
