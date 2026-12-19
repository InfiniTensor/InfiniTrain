#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/sgd_update.h"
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

// Vectorized FP32 path: 128-bit loads/stores per thread. Parameter gradients
// are updated one tensor at a time, so this kernel runs dozens of times per
// step; cutting the memory transactions in four measurably reduces the total.
__global__ void AccumulateGradKernelVec4(const float *__restrict__ grad_ptr,
                                         float rate,
                                         float *__restrict__ tensor_ptr,
                                         int64_t vec_count,
                                         int64_t num_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < vec_count) {
    const float4 g = reinterpret_cast<const float4 *>(grad_ptr)[i];
    float4 t = reinterpret_cast<float4 *>(tensor_ptr)[i];
    t.x += g.x * rate;
    t.y += g.y * rate;
    t.z += g.z * rate;
    t.w += g.w * rate;
    reinterpret_cast<float4 *>(tensor_ptr)[i] = t;
  }
  const int64_t tail = vec_count * 4 + i;
  if (tail < num_elements) {
    tensor_ptr[tail] += grad_ptr[tail] * rate;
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

  const auto *grad_ptr = static_cast<const float *>(gradient->DataPtr());
  auto *tensor_ptr = static_cast<float *>(tensor->DataPtr());
  const bool aligned = ((reinterpret_cast<uintptr_t>(grad_ptr) |
                         reinterpret_cast<uintptr_t>(tensor_ptr)) &
                        0xF) == 0;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float>) {
          if (aligned) {
            const int64_t vec_count = static_cast<int64_t>(num_elements) / 4;
            const int vec_blocks = static_cast<int>(std::max<int64_t>(
                1, (vec_count + threads_per_block - 1) / threads_per_block));
            AccumulateGradKernelVec4<<<vec_blocks, threads_per_block, 0,
                                       cuda_stream>>>(
                grad_ptr, rate, tensor_ptr, vec_count,
                static_cast<int64_t>(num_elements));
            return;
          }
        }
        AccumulateGradKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

// Fused SGD update: momentum buffer, weight decay and the parameter update in
// one pass, matching torch.optim.SGD's math:
//   g = grad + weight_decay * param
//   buf = momentum * buf + g
//   param -= lr * buf
// torch.optim.SGD's CUDA foreach path uses TensorIterator pointwise kernels
// with the following rounding order:
//   g = fma(weight_decay, p, grad)        (grad.add(p, alpha=weight_decay))
//   b = momentum * b_old                   (buf.mul_(momentum), rounded)
//   b = b + g                              (buf.add_(g), rounded)
//   p = fma(-lr, b, p)                     (p.add_(b, alpha=-lr))
// Separate __fmul_rn / __fadd_rn avoid FMA contraction between the momentum
// scale and the gradient add so multi-step SGD matches PyTorch bitwise.
template <typename T>
__global__ void SgdUpdateKernel(const T *__restrict__ grad_ptr,
                                T *__restrict__ param_ptr,
                                T *__restrict__ momentum_ptr, float lr,
                                float momentum, float weight_decay,
                                size_t num_elements) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    const float p = common::cuda::Cast<float>(param_ptr[idx]);
    const float raw_grad = common::cuda::Cast<float>(grad_ptr[idx]);
    const float g =
        weight_decay != 0.0f ? __fmaf_rn(weight_decay, p, raw_grad) : raw_grad;
    float b = g;
    if (momentum_ptr != nullptr) {
      const float scaled =
          __fmul_rn(momentum, common::cuda::Cast<float>(momentum_ptr[idx]));
      b = __fadd_rn(scaled, g);
      momentum_ptr[idx] = common::cuda::Cast<T>(b);
    }
    param_ptr[idx] = common::cuda::Cast<T>(__fmaf_rn(-lr, b, p));
  }
}

__global__ void SgdUpdateKernelVec4(const float *__restrict__ grad_ptr,
                                    float *__restrict__ param_ptr,
                                    float *__restrict__ momentum_ptr, float lr,
                                    float momentum, float weight_decay,
                                    int64_t vec_count, int64_t num_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < vec_count) {
    const float4 gv = reinterpret_cast<const float4 *>(grad_ptr)[i];
    float4 p = reinterpret_cast<float4 *>(param_ptr)[i];
    float4 g;
    if (weight_decay != 0.0f) {
      g.x = __fmaf_rn(weight_decay, p.x, gv.x);
      g.y = __fmaf_rn(weight_decay, p.y, gv.y);
      g.z = __fmaf_rn(weight_decay, p.z, gv.z);
      g.w = __fmaf_rn(weight_decay, p.w, gv.w);
    } else {
      g = gv;
    }
    float4 b;
    if (momentum_ptr != nullptr) {
      b = reinterpret_cast<const float4 *>(momentum_ptr)[i];
      b.x = __fadd_rn(__fmul_rn(momentum, b.x), g.x);
      b.y = __fadd_rn(__fmul_rn(momentum, b.y), g.y);
      b.z = __fadd_rn(__fmul_rn(momentum, b.z), g.z);
      b.w = __fadd_rn(__fmul_rn(momentum, b.w), g.w);
      reinterpret_cast<float4 *>(momentum_ptr)[i] = b;
    } else {
      b = g;
    }
    p.x = __fmaf_rn(-lr, b.x, p.x);
    p.y = __fmaf_rn(-lr, b.y, p.y);
    p.z = __fmaf_rn(-lr, b.z, p.z);
    p.w = __fmaf_rn(-lr, b.w, p.w);
    reinterpret_cast<float4 *>(param_ptr)[i] = p;
  }
  const int64_t tail = vec_count * 4 + i;
  if (tail < num_elements) {
    const float pv = param_ptr[tail];
    const float raw_grad = grad_ptr[tail];
    const float gv =
        weight_decay != 0.0f ? __fmaf_rn(weight_decay, pv, raw_grad) : raw_grad;
    float bv = gv;
    if (momentum_ptr != nullptr) {
      bv = __fadd_rn(__fmul_rn(momentum, momentum_ptr[tail]), gv);
      momentum_ptr[tail] = bv;
    }
    param_ptr[tail] = __fmaf_rn(-lr, bv, pv);
  }
}

void SgdUpdate(const std::shared_ptr<Tensor> &grad,
               const std::shared_ptr<Tensor> &param,
               const std::shared_ptr<Tensor> &momentum_buffer, float lr,
               float momentum, float weight_decay) {
  const size_t num_elements = param->NumElements();
  constexpr int threads_per_block = 256;
  const int num_blocks = static_cast<int>(
      (num_elements + threads_per_block - 1) / threads_per_block);

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const auto *grad_ptr = static_cast<const float *>(grad->DataPtr());
  auto *param_ptr = static_cast<float *>(param->DataPtr());
  auto *momentum_ptr = momentum_buffer
                           ? static_cast<float *>(momentum_buffer->DataPtr())
                           : nullptr;
  const bool aligned = ((reinterpret_cast<uintptr_t>(grad_ptr) |
                         reinterpret_cast<uintptr_t>(param_ptr) |
                         reinterpret_cast<uintptr_t>(momentum_ptr)) &
                        0xF) == 0;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float>) {
          if (aligned) {
            const int64_t vec_count = static_cast<int64_t>(num_elements) / 4;
            const int vec_blocks = static_cast<int>(std::max<int64_t>(
                1, (vec_count + threads_per_block - 1) / threads_per_block));
            SgdUpdateKernelVec4<<<vec_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
                grad_ptr, param_ptr, momentum_ptr, lr, momentum, weight_decay,
                vec_count, static_cast<int64_t>(num_elements));
            return;
          }
        }
        SgdUpdateKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()),
            momentum_buffer ? static_cast<T *>(momentum_buffer->DataPtr())
                            : nullptr,
            lr, momentum, weight_decay, num_elements);
      },
      "CUDA SgdUpdate");
}

// Multi-tensor FP32 SGD update. Each block updates a contiguous vec4 chunk of
// one parameter; per-element arithmetic and rounding are identical to
// SgdUpdateKernelVec4 / SgdUpdateKernel, so fused and per-tensor launches are
// bitwise equivalent while cutting host launch and DeviceGuard overhead from
// one launch per parameter to one launch per 32 parameters.
__global__ void SgdUpdateFusedKernel(kernels::SgdUpdateArgs args) {
  int block = static_cast<int>(blockIdx.x);
  int pid = -1;
  int64_t local_block = 0;
  for (int i = 0; i < args.num_params; ++i) {
    const auto blocks = args.params[i].num_blocks;
    if (block < blocks) {
      pid = i;
      local_block = block;
      break;
    }
    block -= static_cast<int>(blocks);
  }
  if (pid < 0) {
    return;
  }
  const auto &p = args.params[pid];
  const float *__restrict__ grad_ptr = p.grad;
  float *__restrict__ param_ptr = p.param;
  float *__restrict__ momentum_ptr = p.momentum;
  const int64_t num_elements = p.num_elements;
  const int64_t vec_count = num_elements / 4;
  const int64_t i = local_block * blockDim.x + threadIdx.x;
  const bool aligned = ((reinterpret_cast<uintptr_t>(grad_ptr) |
                         reinterpret_cast<uintptr_t>(param_ptr) |
                         reinterpret_cast<uintptr_t>(momentum_ptr)) &
                        0xF) == 0;
  if (aligned) {
    if (i < vec_count) {
      const float4 gv = reinterpret_cast<const float4 *>(grad_ptr)[i];
      float4 pv = reinterpret_cast<float4 *>(param_ptr)[i];
      float4 g;
      if (args.weight_decay != 0.0f) {
        g.x = __fmaf_rn(args.weight_decay, pv.x, gv.x);
        g.y = __fmaf_rn(args.weight_decay, pv.y, gv.y);
        g.z = __fmaf_rn(args.weight_decay, pv.z, gv.z);
        g.w = __fmaf_rn(args.weight_decay, pv.w, gv.w);
      } else {
        g = gv;
      }
      float4 b;
      if (momentum_ptr != nullptr) {
        b = reinterpret_cast<const float4 *>(momentum_ptr)[i];
        b.x = __fadd_rn(__fmul_rn(args.momentum, b.x), g.x);
        b.y = __fadd_rn(__fmul_rn(args.momentum, b.y), g.y);
        b.z = __fadd_rn(__fmul_rn(args.momentum, b.z), g.z);
        b.w = __fadd_rn(__fmul_rn(args.momentum, b.w), g.w);
        reinterpret_cast<float4 *>(momentum_ptr)[i] = b;
      } else {
        b = g;
      }
      pv.x = __fmaf_rn(-args.lr, b.x, pv.x);
      pv.y = __fmaf_rn(-args.lr, b.y, pv.y);
      pv.z = __fmaf_rn(-args.lr, b.z, pv.z);
      pv.w = __fmaf_rn(-args.lr, b.w, pv.w);
      reinterpret_cast<float4 *>(param_ptr)[i] = pv;
    }
    const int64_t tail = vec_count * 4 + i;
    if (tail < num_elements) {
      const float pv = param_ptr[tail];
      const float raw_grad = grad_ptr[tail];
      const float g = args.weight_decay != 0.0f
                          ? __fmaf_rn(args.weight_decay, pv, raw_grad)
                          : raw_grad;
      float bv = g;
      if (momentum_ptr != nullptr) {
        bv = __fadd_rn(__fmul_rn(args.momentum, momentum_ptr[tail]), g);
        momentum_ptr[tail] = bv;
      }
      param_ptr[tail] = __fmaf_rn(-args.lr, bv, pv);
    }
  } else if (i < num_elements) {
    const float pv = param_ptr[i];
    const float raw_grad = grad_ptr[i];
    const float g = args.weight_decay != 0.0f
                        ? __fmaf_rn(args.weight_decay, pv, raw_grad)
                        : raw_grad;
    float bv = g;
    if (momentum_ptr != nullptr) {
      bv = __fadd_rn(__fmul_rn(args.momentum, momentum_ptr[i]), g);
      momentum_ptr[i] = bv;
    }
    param_ptr[i] = __fmaf_rn(-args.lr, bv, pv);
  }
}

void SgdUpdateFused(kernels::SgdUpdateArgs args) {
  if (args.num_params <= 0) {
    return;
  }
  int64_t total_blocks = 0;
  for (int i = 0; i < args.num_params; ++i) {
    total_blocks += args.params[i].num_blocks;
  }
  if (total_blocks <= 0) {
    return;
  }
  constexpr int threads_per_block = 256;
  Device device(Device::DeviceType::kCUDA, args.device_index);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  SgdUpdateFusedKernel<<<static_cast<unsigned int>(total_blocks),
                         threads_per_block, 0, cuda_stream>>>(args);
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
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SgdUpdate)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SgdUpdateFused)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
