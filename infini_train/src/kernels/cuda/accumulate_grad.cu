#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMultiTensorMaxChunk = 64;
constexpr int kMultiTensorThreads = 256;
constexpr int kMultiTensorBlockElems = 1024;

template <typename T>
struct Vec128 {
  static constexpr int kElems = 16 / sizeof(T);
  union Storage {
    uint4 raw;
    T vals[kElems];
  };
};

struct SGDChunkArgs {
  const float *grads[kMultiTensorMaxChunk];
  float *params[kMultiTensorMaxChunk];
  float *bufs[kMultiTensorMaxChunk];
  size_t sizes[kMultiTensorMaxChunk];
  int prefix_blocks[kMultiTensorMaxChunk + 1];
  int num_tensors;
};

struct UnscaleChunkArgs {
  float *grads[kMultiTensorMaxChunk];
  size_t sizes[kMultiTensorMaxChunk];
  int prefix_blocks[kMultiTensorMaxChunk + 1];
  int num_tensors;
};

__device__ __forceinline__ int LocateTensorIdx(const int *prefix_blocks,
                                               int num_tensors, int block_id) {
  int lo = 0;
  int hi = num_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (prefix_blocks[mid] <= block_id) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

template <typename T>
__global__ void AccumulateGradVecKernel(const T *__restrict__ grad_ptr,
                                        float rate, T *__restrict__ tensor_ptr,
                                        size_t num_elements) {
  constexpr int kElems = Vec128<T>::kElems;
  const size_t n_vec = num_elements / kElems;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *g_v = reinterpret_cast<const uint4 *>(grad_ptr);
  uint4 *t_v = reinterpret_cast<uint4 *>(tensor_ptr);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n_vec; idx += stride) {
    typename Vec128<T>::Storage g_st, t_st;
    g_st.raw = g_v[idx];
    t_st.raw = t_v[idx];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float v = fmaf(common::cuda::Cast<float>(g_st.vals[i]), rate,
                           common::cuda::Cast<float>(t_st.vals[i]));
      t_st.vals[i] = common::cuda::Cast<T>(v);
    }
    t_v[idx] = t_st.raw;
  }
  const size_t tail = n_vec * kElems;
  for (size_t idx =
           tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    const float v = fmaf(common::cuda::Cast<float>(grad_ptr[idx]), rate,
                         common::cuda::Cast<float>(tensor_ptr[idx]));
    tensor_ptr[idx] = common::cuda::Cast<T>(v);
  }
}

__global__ void SGDMultiTensorKernel(SGDChunkArgs args, float learning_rate,
                                     float momentum, float weight_decay,
                                     bool is_first_step) {
  const int b = static_cast<int>(blockIdx.x);
  const int t = LocateTensorIdx(args.prefix_blocks, args.num_tensors, b);
  const int local_block = b - args.prefix_blocks[t];
  const size_t base =
      static_cast<size_t>(local_block) * kMultiTensorBlockElems + threadIdx.x;
  const size_t n = args.sizes[t];
  const float *__restrict__ grad_data = args.grads[t];
  float *__restrict__ param_data = args.params[t];
  float *__restrict__ buf_data = args.bufs[t];

#pragma unroll
  for (int iter = 0; iter < kMultiTensorBlockElems / kMultiTensorThreads;
       ++iter) {
    const size_t idx = base + static_cast<size_t>(iter) * kMultiTensorThreads;
    if (idx < n) {
      float p = param_data[idx];
      float d_p = grad_data[idx];
      if (weight_decay != 0.0f) {
        d_p = fmaf(weight_decay, p, d_p);
      }
      if (momentum != 0.0f && buf_data != nullptr) {
        float bv = is_first_step ? d_p : fmaf(momentum, buf_data[idx], d_p);
        buf_data[idx] = bv;
        d_p = bv;
      }
      param_data[idx] = fmaf(-learning_rate, d_p, p);
    }
  }
}

__global__ void UnscaleMultiTensorKernel(UnscaleChunkArgs args, float inv_scale,
                                         float *__restrict__ found_inf) {
  const int b = static_cast<int>(blockIdx.x);
  const int t = LocateTensorIdx(args.prefix_blocks, args.num_tensors, b);
  const int local_block = b - args.prefix_blocks[t];
  const size_t base =
      static_cast<size_t>(local_block) * kMultiTensorBlockElems + threadIdx.x;
  const size_t n = args.sizes[t];
  float *__restrict__ grad_data = args.grads[t];

  bool local_inf = false;
#pragma unroll
  for (int iter = 0; iter < kMultiTensorBlockElems / kMultiTensorThreads;
       ++iter) {
    const size_t idx = base + static_cast<size_t>(iter) * kMultiTensorThreads;
    if (idx < n) {
      const float v = grad_data[idx] * inv_scale;
      if (!isfinite(v)) {
        local_inf = true;
      }
      grad_data[idx] = v;
    }
  }
  if (local_inf) {
    *found_inf = 1.0f;
  }
}

}  // namespace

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

  const bool aligned =
      (reinterpret_cast<uintptr_t>(gradient->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(tensor->DataPtr()) % 16 == 0);

  constexpr int kThreads = 256;
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        if (aligned && num_elements >= static_cast<size_t>(Vec128<T>::kElems)) {
          const size_t n_vec =
              (num_elements + Vec128<T>::kElems - 1) / Vec128<T>::kElems;
          const int blocks = static_cast<int>(
              std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
          AccumulateGradVecKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(gradient->DataPtr()), rate,
              static_cast<T *>(tensor->DataPtr()), num_elements);
        } else {
          const int blocks =
              static_cast<int>((num_elements + kThreads - 1) / kThreads);
          AccumulateGradKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(gradient->DataPtr()), rate,
              static_cast<T *>(tensor->DataPtr()), num_elements);
        }
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__global__ void SGDAccumulateGradKernel(const T *grad_data, T *param_data,
                                        T *buf_data, size_t num_elements,
                                        float learning_rate, float momentum,
                                        float weight_decay,
                                        bool is_first_step) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float p = common::cuda::Cast<float>(param_data[idx]);
    float d_p = common::cuda::Cast<float>(grad_data[idx]);
    if (weight_decay != 0.0f) {
      d_p += weight_decay * p;
    }
    if (momentum != 0.0f && buf_data != nullptr) {
      float b =
          is_first_step
              ? d_p
              : (momentum * common::cuda::Cast<float>(buf_data[idx]) + d_p);
      buf_data[idx] = common::cuda::Cast<T>(b);
      d_p = b;
    }
    param_data[idx] = common::cuda::Cast<T>(p - learning_rate * d_p);
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       bool is_first_step) {
  size_t num_elements = grad->NumElements();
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
        T *buf_ptr = momentum_buffer
                         ? static_cast<T *>(momentum_buffer->DataPtr())
                         : nullptr;
        SGDAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), buf_ptr, num_elements,
            learning_rate, momentum, weight_decay, is_first_step);
      },
      "CUDA SGDAccumulateGrad");
}

void SGDAccumulateGradMultiTensor(
    const std::vector<std::shared_ptr<Tensor>> &grads,
    const std::vector<std::shared_ptr<Tensor>> &params,
    const std::vector<std::shared_ptr<Tensor>> &momentum_buffers,
    float learning_rate, float momentum, float weight_decay,
    bool is_first_step) {
  CHECK_EQ(grads.size(), params.size());
  if (grads.empty()) {
    return;
  }
  auto device = grads[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t total = grads.size();
  for (size_t start = 0; start < total; start += kMultiTensorMaxChunk) {
    SGDChunkArgs args{};
    args.prefix_blocks[0] = 0;
    int count = 0;
    const size_t end = std::min(total, start + kMultiTensorMaxChunk);
    for (size_t i = start; i < end; ++i) {
      const size_t n = grads[i]->NumElements();
      if (n == 0) {
        continue;
      }
      args.grads[count] = static_cast<const float *>(grads[i]->DataPtr());
      args.params[count] = static_cast<float *>(params[i]->DataPtr());
      args.bufs[count] =
          (!momentum_buffers.empty() && momentum_buffers[i])
              ? static_cast<float *>(momentum_buffers[i]->DataPtr())
              : nullptr;
      args.sizes[count] = n;
      const int nblocks = static_cast<int>((n + kMultiTensorBlockElems - 1) /
                                           kMultiTensorBlockElems);
      args.prefix_blocks[count + 1] = args.prefix_blocks[count] + nblocks;
      ++count;
    }
    if (count == 0) {
      continue;
    }
    args.num_tensors = count;
    const int total_blocks = args.prefix_blocks[count];
    SGDMultiTensorKernel<<<total_blocks, kMultiTensorThreads, 0, cuda_stream>>>(
        args, learning_rate, momentum, weight_decay, is_first_step);
  }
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

__global__ void UnscaleGradAndCheckInfKernel(float *grad_data,
                                             size_t num_elements,
                                             float inv_scale,
                                             float *found_inf) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float v = grad_data[idx] * inv_scale;
    if (!isfinite(v)) {
      *found_inf = 1.0f;
    }
    grad_data[idx] = v;
  }
}

void UnscaleGradAndCheckInf(const std::shared_ptr<Tensor> &grad,
                            float inv_scale,
                            const std::shared_ptr<Tensor> &found_inf) {
  CHECK_EQ(static_cast<int>(grad->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(found_inf->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int num_blocks =
      static_cast<int>((num_elements + kThreads - 1) / kThreads);
  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  UnscaleGradAndCheckInfKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
      static_cast<float *>(grad->DataPtr()), num_elements, inv_scale,
      static_cast<float *>(found_inf->DataPtr()));
}

void UnscaleGradAndCheckInfMultiTensor(
    const std::vector<std::shared_ptr<Tensor>> &grads, float inv_scale,
    const std::shared_ptr<Tensor> &found_inf) {
  if (grads.empty()) {
    return;
  }
  auto device = grads[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  float *found_inf_ptr = static_cast<float *>(found_inf->DataPtr());

  const size_t total = grads.size();
  for (size_t start = 0; start < total; start += kMultiTensorMaxChunk) {
    UnscaleChunkArgs args{};
    args.prefix_blocks[0] = 0;
    int count = 0;
    const size_t end = std::min(total, start + kMultiTensorMaxChunk);
    for (size_t i = start; i < end; ++i) {
      const size_t n = grads[i]->NumElements();
      if (n == 0) {
        continue;
      }
      args.grads[count] = static_cast<float *>(grads[i]->DataPtr());
      args.sizes[count] = n;
      const int nblocks = static_cast<int>((n + kMultiTensorBlockElems - 1) /
                                           kMultiTensorBlockElems);
      args.prefix_blocks[count + 1] = args.prefix_blocks[count] + nblocks;
      ++count;
    }
    if (count == 0) {
      continue;
    }
    args.num_tensors = count;
    const int total_blocks = args.prefix_blocks[count];
    UnscaleMultiTensorKernel<<<total_blocks, kMultiTensorThreads, 0,
                               cuda_stream>>>(args, inv_scale, found_inf_ptr);
  }
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradMultiTensor)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleGradAndCheckInf)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleGradAndCheckInfMultiTensor)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
