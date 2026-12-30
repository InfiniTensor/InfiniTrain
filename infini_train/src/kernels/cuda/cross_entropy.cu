#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

__device__ __forceinline__ void ValidateLabel(int64_t label, int classes) {
  if (label < 0 || label >= classes) {
    // Keep a useful device-side assertion in debug builds.  __trap() remains
    // active in Release builds where NDEBUG removes the assert macro.
    assert(false && "cross entropy target is out of range");
    __trap();
  }
}
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, InputType *__restrict__ loss_ptr,
    int bs, int num_classes) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    TargetType target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int sample_idx = blockIdx.x;
  if (sample_idx >= bs) {
    return;
  }

  const int tid = threadIdx.x;
  const size_t base = sample_idx * num_classes;

  if (tid == 0) {
    shared.target_class = target_ptr[sample_idx];
    ValidateLabel(static_cast<int64_t>(shared.target_class), num_classes);
  }
  __syncthreads();

  // calculate the max
  float thread_max = kNegativeInfinity;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_max =
        fmaxf(thread_max, common::cuda::Cast<float>(input_ptr[base + i]));
  }
  const float block_max = cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce)
                              .Reduce(thread_max, CubMaxOp());
  if (tid == 0) {
    shared.max_logit = block_max;
  }
  __syncthreads();

  // calculate the sum of exponents
  float thread_sum = 0.0f;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_sum +=
        expf(common::cuda::Cast<float>(input_ptr[base + i]) - shared.max_logit);
  }
  const float block_sum =
      cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
  if (tid == 0) {
    shared.sum_exp = block_sum;
  }
  __syncthreads();

  // calculate the loss
  if (tid == 0) {
    const float target_val =
        common::cuda::Cast<float>(
            input_ptr[base + common::cuda::Cast<size_t>(shared.target_class)]) -
        shared.max_logit;
    loss_ptr[sample_idx] = logf(shared.sum_exp) - target_val;
  }
}

// A warp owns each short row. Both directions use the same rounded log
// probabilities, including the subtraction order of log-softmax and NLL.
template <bool Backward, typename Target, typename T>
__global__ void WarpCrossEntropy(const T *input, const Target *labels,
                                 const T *upstream, T *output, int batch,
                                 int classes) {
  int sample = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (sample >= batch) return;
  int lane = threadIdx.x % 32;
  int64_t offset = int64_t(sample) * classes;
  float x = lane < classes ? common::cuda::Cast<float>(input[offset + lane])
                           : kNegativeInfinity;
  float maximum = x;
  for (int delta = 16; delta; delta /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
  float sum = expf(x - maximum);
  for (int delta = 16; delta; delta /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, delta);
  float logp = (x - maximum) - logf(sum);
  const int64_t raw_label = static_cast<int64_t>(labels[sample]);
  ValidateLabel(raw_label, classes);
  const int label = static_cast<int>(raw_label);
  if constexpr (Backward) {
    if (lane < classes) {
      float scale = common::cuda::Cast<float>(upstream[0]) / batch;
      output[offset + lane] = common::cuda::Cast<T>(
          fmaf(expf(logp), scale, lane == label ? -scale : 0.f));
    }
  } else if (lane == label)
    output[sample] = common::cuda::Cast<T>(-logp);
}

template <int Threads, typename T>
__global__ void MeanLoss(const T *values, T *mean, int count) {
  __shared__ typename cub::BlockReduce<float, Threads>::TempStorage temp;
  float subtotal = 0.0f;
  for (int i = threadIdx.x; i < count; i += Threads) {
    subtotal += common::cuda::Cast<float>(values[i]);
  }
  float total = cub::BlockReduce<float, Threads>(temp).Sum(subtotal);
  if (threadIdx.x == 0) mean[0] = common::cuda::Cast<T>(total / count);
}

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), 1,
                                 std::multiplies<int64_t>{});
  const int num_classes = *input_dims.rbegin();

  auto batched_output = std::make_shared<Tensor>(
      std::vector<int64_t>{bs}, input->Dtype(), input->GetDevice());

  constexpr int threads_per_block = 256;
  int num_blocks = bs;

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  return core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kUINT8, DataType::kINT64>,
      DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(target->DataPtr());
        const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
        Tinput *batched_loss_ptr =
            static_cast<Tinput *>(batched_output->DataPtr());
        if (num_classes <= 32)
          WarpCrossEntropy<false>
              <<<(bs + 7) / 8, threads_per_block, 0, cuda_stream>>>(
                  input_ptr, target_ptr, static_cast<const Tinput *>(nullptr),
                  batched_loss_ptr, bs, num_classes);
        else
          CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  input_ptr, target_ptr, batched_loss_ptr, bs, num_classes);

        auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             input->Dtype(), device);
        MeanLoss<threads_per_block><<<1, threads_per_block, 0, cuda_stream>>>(
            batched_loss_ptr, static_cast<Tinput *>(loss->DataPtr()), bs);
        CUDA_CHECK(cudaGetLastError());
        return loss;
      },
      "CUDA CrossEntropyForward");
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyBackwardKernel(
    const InputType *__restrict__ input_ptr,
    InputType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const InputType *__restrict__ output_grad_ptr, int bs, int num_classes) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    int64_t target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int tid = threadIdx.x;
  const int idx = blockIdx.x;

  if (idx >= bs) {
    return;
  }

  const size_t idx_base = idx * num_classes;

  if (tid == 0) {
    shared.target_class = static_cast<int64_t>(target_ptr[idx]);
    ValidateLabel(shared.target_class, num_classes);
  }
  __syncthreads();

  // calculate the max
  float thread_max = kNegativeInfinity;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_max =
        fmaxf(thread_max, common::cuda::Cast<float>(input_ptr[idx_base + i]));
  }
  const float block_max = cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce)
                              .Reduce(thread_max, CubMaxOp());
  if (tid == 0) {
    shared.max_logit = block_max;
  }
  __syncthreads();

  // calculate the sum
  float thread_sum = 0.0f;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_sum += expf(common::cuda::Cast<float>(input_ptr[idx_base + i]) -
                       shared.max_logit);
  }

  const float block_sum =
      cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
  if (tid == 0) {
    shared.sum_exp = block_sum;
  }
  __syncthreads();

  // calculate the gradient
  const float inv_bs = 1.0f / bs;
  const float scale = 1.0f / shared.sum_exp;
  const int64_t target = shared.target_class;

  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    const int global_idx = idx_base + i;
    const float exp_val = expf(
        common::cuda::Cast<float>(input_ptr[global_idx]) - shared.max_logit);
    input_grad_ptr[global_idx] = common::cuda::Cast<InputType>(
        (exp_val * scale - (i == target)) * inv_bs *
        common::cuda::Cast<float>(output_grad_ptr[0]));
  }
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), 1,
                                 std::multiplies<int64_t>{});
  const int num_classes = *input_dims.rbegin();

  auto input_casted = std::make_shared<Tensor>(input->To(grad_output->Dtype()));

  CHECK_EQ(grad_output->Dims().size(), 0);
  auto grad_input = std::make_shared<Tensor>(
      input_casted->Dims(), input_casted->Dtype(), grad_output->GetDevice());

  constexpr int threads_per_block = 256;
  int num_blocks = bs;

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input_casted->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        // One sample block writes all of its num_classes gradient elements; no
        // Fill is needed.
        const Tinput *output_grad_ptr =
            static_cast<const Tinput *>(grad_output->DataPtr());
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(target->DataPtr());
        const Tinput *input_ptr =
            static_cast<const Tinput *>(input_casted->DataPtr());
        Tinput *input_grad_ptr = static_cast<Tinput *>(grad_input->DataPtr());

        if (num_classes <= 32)
          WarpCrossEntropy<true>
              <<<(bs + 7) / 8, threads_per_block, 0, cuda_stream>>>(
                  input_ptr, target_ptr, output_grad_ptr, input_grad_ptr, bs,
                  num_classes);
        else
          CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                  num_classes);
      },
      "CUDA CrossEntropyBackward");
  CUDA_CHECK(cudaGetLastError());

  return {grad_input};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
