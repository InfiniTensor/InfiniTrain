#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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
__global__ void SGDAccumulateGradKernel(const T *grad_data, T *param_data,
                                        T *buf_data, size_t num_elements,
                                        float learning_rate, float momentum,
                                        float weight_decay, int64_t t) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  float param_val = common::cuda::Cast<float>(param_data[idx]);
  float d_p = common::cuda::Cast<float>(grad_data[idx]);
  if (weight_decay != 0.0f) {
    d_p += weight_decay * param_val;
  }
  if (momentum != 0.0f && buf_data != nullptr) {
    // Match the rounding of a separate momentum multiply followed by add.
    float buf_val =
        (t == 1)
            ? d_p
            : __fmul_rn(momentum, common::cuda::Cast<float>(buf_data[idx])) +
                  d_p;
    buf_data[idx] = common::cuda::Cast<T>(buf_val);
    d_p = buf_val;
  }
  param_data[idx] = common::cuda::Cast<T>(param_val - learning_rate * d_p);
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       int64_t t) {
  size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  int threads_per_block = 256;
  int num_blocks = static_cast<int>((num_elements + threads_per_block - 1) /
                                    threads_per_block);

  auto device = param->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        T *buf_ptr = momentum_buffer != nullptr
                         ? static_cast<T *>(momentum_buffer->DataPtr())
                         : nullptr;
        SGDAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), buf_ptr, num_elements,
            learning_rate, momentum, weight_decay, t);
      },
      "CUDA SGDAccumulateGrad");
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
__global__ void UnscaleGradAndCheckInfKernel(T *__restrict__ grad_ptr,
                                             size_t num_elements,
                                             float inv_scale,
                                             float *__restrict__ found_inf) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  const float raw = common::cuda::Cast<float>(grad_ptr[idx]);
  const float val = raw * inv_scale;
  if (!isfinite(raw) || !isfinite(val)) {
    found_inf[0] = 1.0f;
  } else {
    grad_ptr[idx] = common::cuda::Cast<T>(val);
  }
}

void UnscaleGradAndCheckInf(const std::shared_ptr<Tensor> &grad,
                            float inv_scale,
                            const std::shared_ptr<Tensor> &found_inf) {
  CHECK(grad != nullptr);
  CHECK(found_inf != nullptr);
  CHECK_EQ(static_cast<int>(found_inf->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_GE(found_inf->NumElements(), 1U);

  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  constexpr int kThreads = 256;
  const int num_blocks =
      static_cast<int>((num_elements + kThreads - 1) / kThreads);
  const auto device = grad->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        UnscaleGradAndCheckInfKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<T *>(grad->DataPtr()), num_elements, inv_scale,
            static_cast<float *>(found_inf->DataPtr()));
      },
      "CUDA UnscaleGradAndCheckInf");
}

namespace {

constexpr int kMaxMultiTensorBatch = 32;

template <typename T>
struct SgdBatchArgs {
  const T *grad_ptrs[kMaxMultiTensorBatch];
  T *param_ptrs[kMaxMultiTensorBatch];
  T *buf_ptrs[kMaxMultiTensorBatch];
  size_t numels[kMaxMultiTensorBatch];
  int block_offsets[kMaxMultiTensorBatch + 1];
  int count;
};

template <typename T>
__global__ void SGDAccumulateGradBatchKernel(SgdBatchArgs<T> args,
                                             float learning_rate,
                                             float momentum, float weight_decay,
                                             int64_t t) {
  const int bid = static_cast<int>(blockIdx.x);
  int lo = 0;
  int hi = args.count - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (bid < args.block_offsets[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const size_t idx =
      static_cast<size_t>(bid - args.block_offsets[lo]) * blockDim.x +
      threadIdx.x;
  if (idx >= args.numels[lo]) {
    return;
  }
  T *param_data = args.param_ptrs[lo];
  T *buf_data = args.buf_ptrs[lo];
  float param_val = common::cuda::Cast<float>(param_data[idx]);
  float d_p = common::cuda::Cast<float>(args.grad_ptrs[lo][idx]);
  if (weight_decay != 0.0f) {
    d_p += weight_decay * param_val;
  }
  if (momentum != 0.0f && buf_data != nullptr) {
    float buf_val =
        (t == 1)
            ? d_p
            : __fmul_rn(momentum, common::cuda::Cast<float>(buf_data[idx])) +
                  d_p;
    buf_data[idx] = common::cuda::Cast<T>(buf_val);
    d_p = buf_val;
  }
  param_data[idx] = common::cuda::Cast<T>(param_val - learning_rate * d_p);
}

template <typename T>
struct UnscaleBatchArgs {
  T *grad_ptrs[kMaxMultiTensorBatch];
  size_t numels[kMaxMultiTensorBatch];
  int block_offsets[kMaxMultiTensorBatch + 1];
  int count;
};

template <typename T>
__global__ void UnscaleGradsAndCheckInfBatchKernel(
    UnscaleBatchArgs<T> args, float inv_scale, float *__restrict__ found_inf) {
  const int bid = static_cast<int>(blockIdx.x);
  int lo = 0;
  int hi = args.count - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (bid < args.block_offsets[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const size_t idx =
      static_cast<size_t>(bid - args.block_offsets[lo]) * blockDim.x +
      threadIdx.x;
  if (idx >= args.numels[lo]) {
    return;
  }
  T *grad_ptr = args.grad_ptrs[lo];
  const float raw = common::cuda::Cast<float>(grad_ptr[idx]);
  const float val = raw * inv_scale;
  if (!isfinite(raw) || !isfinite(val)) {
    found_inf[0] = 1.0f;
  } else {
    grad_ptr[idx] = common::cuda::Cast<T>(val);
  }
}

}  // namespace

void SGDAccumulateGradBatch(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *momentum_buffers,
    float learning_rate, float momentum, float weight_decay, int64_t t) {
  CHECK(grads != nullptr);
  CHECK(params != nullptr);
  CHECK(momentum_buffers != nullptr);
  CHECK_EQ(grads->size(), params->size());
  CHECK_EQ(grads->size(), momentum_buffers->size());
  if (grads->empty()) {
    return;
  }

  const auto device = (*params)[0]->GetDevice();
  const auto dtype = (*grads)[0]->Dtype();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  constexpr int kMaxGridBlocks = std::numeric_limits<int>::max() / 2;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        SgdBatchArgs<T> args{};
        args.block_offsets[0] = 0;
        args.count = 0;

        auto flush = [&]() {
          if (args.count == 0) {
            return;
          }
          const int total_blocks = args.block_offsets[args.count];
          SGDAccumulateGradBatchKernel<T>
              <<<total_blocks, kThreads, 0, cuda_stream>>>(
                  args, learning_rate, momentum, weight_decay, t);
          args.block_offsets[0] = 0;
          args.count = 0;
        };

        for (size_t i = 0; i < grads->size(); ++i) {
          const auto &grad = (*grads)[i];
          const auto &param = (*params)[i];
          const auto &buf = (*momentum_buffers)[i];
          const size_t numel = grad->NumElements();
          if (numel == 0) {
            continue;
          }
          const size_t blocks_sz = (numel + kThreads - 1) / kThreads;
          CHECK_LE(blocks_sz, static_cast<size_t>(kMaxGridBlocks));
          const int blocks = static_cast<int>(blocks_sz);
          if (args.count == kMaxMultiTensorBatch ||
              args.block_offsets[args.count] > kMaxGridBlocks - blocks) {
            flush();
          }
          const int slot = args.count;
          args.grad_ptrs[slot] = static_cast<const T *>(grad->DataPtr());
          args.param_ptrs[slot] = static_cast<T *>(param->DataPtr());
          args.buf_ptrs[slot] =
              buf != nullptr ? static_cast<T *>(buf->DataPtr()) : nullptr;
          args.numels[slot] = numel;
          args.block_offsets[slot + 1] = args.block_offsets[slot] + blocks;
          ++args.count;
        }
        flush();
      },
      "CUDA SGDAccumulateGradBatch");
}

void UnscaleGradsAndCheckInfBatch(
    const std::vector<std::shared_ptr<Tensor>> *grads, float inv_scale,
    const std::shared_ptr<Tensor> &found_inf) {
  CHECK(grads != nullptr);
  CHECK(found_inf != nullptr);
  CHECK_EQ(static_cast<int>(found_inf->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_GE(found_inf->NumElements(), 1U);
  if (grads->empty()) {
    return;
  }

  const auto device = (*grads)[0]->GetDevice();
  const auto dtype = (*grads)[0]->Dtype();
  for (const auto &grad : *grads) {
    CHECK(grad != nullptr);
    if (grad->GetDevice() != device || grad->Dtype() != dtype) {
      for (const auto &item : *grads) {
        UnscaleGradAndCheckInf(item, inv_scale, found_inf);
      }
      return;
    }
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  constexpr int kMaxGridBlocks = std::numeric_limits<int>::max() / 2;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        UnscaleBatchArgs<T> args{};
        args.block_offsets[0] = 0;
        args.count = 0;
        auto *found_inf_ptr = static_cast<float *>(found_inf->DataPtr());

        auto flush = [&]() {
          if (args.count == 0) {
            return;
          }
          const int total_blocks = args.block_offsets[args.count];
          UnscaleGradsAndCheckInfBatchKernel<T>
              <<<total_blocks, kThreads, 0, cuda_stream>>>(args, inv_scale,
                                                           found_inf_ptr);
          args.block_offsets[0] = 0;
          args.count = 0;
        };

        for (const auto &grad : *grads) {
          const size_t numel = grad->NumElements();
          if (numel == 0) {
            continue;
          }
          const size_t blocks_sz = (numel + kThreads - 1) / kThreads;
          CHECK_LE(blocks_sz, static_cast<size_t>(kMaxGridBlocks));
          const int blocks = static_cast<int>(blocks_sz);
          if (args.count == kMaxMultiTensorBatch ||
              args.block_offsets[args.count] > kMaxGridBlocks - blocks) {
            flush();
          }
          const int slot = args.count;
          args.grad_ptrs[slot] = static_cast<T *>(grad->DataPtr());
          args.numels[slot] = numel;
          args.block_offsets[slot + 1] = args.block_offsets[slot] + blocks;
          ++args.count;
        }
        flush();
      },
      "CUDA UnscaleGradsAndCheckInfBatch");
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradBatch)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleGradAndCheckInf)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(UnscaleGradsAndCheckInfBatch)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
