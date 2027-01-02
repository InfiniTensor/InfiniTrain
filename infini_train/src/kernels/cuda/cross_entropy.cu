#include <algorithm>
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

inline int Log2Ceil(int value) {
  int log2_value = 0;
  while ((1 << log2_value) < value) ++log2_value;
  return log2_value;
}

// Mirrors PyTorch's persistent warp softmax path used by log_softmax for
// inner_size == 1 and dim_size <= 2048: every lane reduces its elements with
// an XOR butterfly tree over warp_size lanes (the same order as
// PersistentSoftmax.cuh). Keeping this arithmetic identical makes
// CrossEntropyLoss gradients bitwise-aligned with PyTorch CUDA.
template <typename ElementOp>
__device__ __forceinline__ void WarpRowReduce(float &value, int warp_size,
                                              ElementOp op) {
  for (int offset = warp_size / 2; offset > 0; offset /= 2) {
    value = op(value, __shfl_xor_sync(0xffffffffu, value, offset, warp_size));
  }
}

struct MaxOp {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return a < b ? b : a;
  }
};

struct AddOp {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return a + b;
  }
};

__device__ __forceinline__ float LogSoftMaxRowLogSum(const float *input,
                                                     int base, int num_classes,
                                                     int warp_size, int lane,
                                                     float &max_value) {
  max_value = kNegativeInfinity;
  for (int cls = lane; cls < num_classes; cls += warp_size) {
    max_value = MaxOp()(max_value, input[base + cls]);
  }
  WarpRowReduce(max_value, warp_size, MaxOp());
  float sum = 0.0f;
  for (int cls = lane; cls < num_classes; cls += warp_size) {
    sum += expf(input[base + cls] - max_value);
  }
  WarpRowReduce(sum, warp_size, AddOp());
  return logf(sum);
}

__device__ __forceinline__ float LsElement(float element, float max_value,
                                           float log_sum) {
  return element - max_value - log_sum;
}
}  // namespace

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

// Reduce the per-sample losses to their mean entirely on the device.
template <size_t BLOCK_SIZE, typename InputType>
__global__ void CrossEntropyMeanKernel(const InputType *__restrict__ losses,
                                       InputType *__restrict__ out, int n) {
  __shared__ typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  float thread_sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += BLOCK_SIZE) {
    thread_sum += common::cuda::Cast<float>(losses[i]);
  }
  const float total =
      cub::BlockReduce<float, BLOCK_SIZE>(reduce).Sum(thread_sum);
  if (threadIdx.x == 0) {
    *out = common::cuda::Cast<InputType>(total / static_cast<float>(n));
  }
}

template <typename TargetType>
__global__ void CrossEntropyWarpForwardKernel(
    const float *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, float *__restrict__ loss_ptr,
    int bs, int num_classes, int warp_size, int rows_per_block) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * rows_per_block + threadIdx.y;
  const bool valid = lane < warp_size && row < bs;
  const int safe_row = row < bs ? row : bs - 1;
  const int base = safe_row * num_classes;
  const float *row_ptr = input_ptr + base;
  float max_value = kNegativeInfinity;
  const float log_sum =
      LogSoftMaxRowLogSum(row_ptr, 0, num_classes, warp_size, lane, max_value);
  if (valid && lane == 0) {
    const int target = static_cast<int>(target_ptr[safe_row]);
    const float ls = LsElement(row_ptr[target], max_value, log_sum);
    loss_ptr[safe_row] = -ls;
  }
}

__global__ void CrossEntropyMeanPyTorchKernel(const float *__restrict__ losses,
                                              float *__restrict__ out, int n,
                                              int num_threads) {
  extern __shared__ float shared[];
  float acc = 0.0f;
  float weight = 0.0f;
  for (int i = threadIdx.x; i < n; i += num_threads) {
    acc += losses[i];
    weight += 1.0f;
  }
  shared[threadIdx.x] = acc;
  shared[num_threads + threadIdx.x] = weight;
  __syncthreads();
  for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
      shared[num_threads + threadIdx.x] +=
          shared[num_threads + threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *out = shared[0] / shared[num_threads];
  }
}

template <typename TargetType>
__global__ void CrossEntropyWarpBackwardKernel(
    const float *__restrict__ input_ptr, float *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const float *__restrict__ output_grad_ptr, int bs, int num_classes,
    int warp_size, int rows_per_block, float total_weight) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * rows_per_block + threadIdx.y;
  const bool valid = lane < warp_size && row < bs;
  const int safe_row = row < bs ? row : bs - 1;
  const int base = safe_row * num_classes;
  const float *row_ptr = input_ptr + base;
  float max_value = kNegativeInfinity;
  const float log_sum =
      LogSoftMaxRowLogSum(row_ptr, 0, num_classes, warp_size, lane, max_value);
  const int target = static_cast<int>(target_ptr[safe_row]);
  // nll_loss_backward (mean reduction): grad at target =
  // -(grad_output / total_weight), zero elsewhere.
  const float upstream = output_grad_ptr[0];
  const float grad_target = -(upstream / total_weight);
  float grad_sum = 0.0f;
  for (int cls = lane; cls < num_classes; cls += warp_size) {
    if (cls == target) {
      grad_sum = grad_target;
    }
  }
  WarpRowReduce(grad_sum, warp_size, AddOp());
  if (valid) {
    for (int cls = lane; cls < num_classes; cls += warp_size) {
      const float ls = LsElement(row_ptr[cls], max_value, log_sum);
      const float grad_reg = cls == target ? grad_target : 0.0f;
      // log_softmax_backward: grad - exp(log_softmax) * sum(grad).
      input_grad_ptr[base + cls] = grad_reg - expf(ls) * grad_sum;
    }
  }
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
        auto loss = std::make_shared<Tensor>(
            std::vector<int64_t>{}, input->Dtype(), input->GetDevice());
        if constexpr (std::is_same_v<Tinput, float>) {
          if (num_classes <= 2048) {
            constexpr int kThreadsPerBlock = 128;
            const int log2 = Log2Ceil(num_classes);
            const int warp_size = std::min(1 << log2, 32);
            const int rows_per_block =
                std::max(1, kThreadsPerBlock / warp_size);
            const int grid = (bs + rows_per_block - 1) / rows_per_block;
            CrossEntropyWarpForwardKernel<Ttarget>
                <<<grid, dim3(warp_size, rows_per_block), 0, cuda_stream>>>(
                    input_ptr, target_ptr, batched_loss_ptr, bs, num_classes,
                    warp_size, rows_per_block);
            const int mean_shift = static_cast<int>(
                std::lround(std::log2(static_cast<double>(bs) / 16.0)));
            const int mean_threads =
                mean_shift <= 5
                    ? 32
                    : std::clamp(1 << std::min(mean_shift, 20), 32, 1024);
            const size_t shmem = 2 * mean_threads * sizeof(float);
            CrossEntropyMeanPyTorchKernel<<<1, mean_threads, shmem,
                                            cuda_stream>>>(
                batched_loss_ptr, static_cast<Tinput *>(loss->DataPtr()), bs,
                mean_threads);
            return loss;
          }
        }
        CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, bs, num_classes);
        CrossEntropyMeanKernel<threads_per_block, Tinput>
            <<<1, threads_per_block, 0, cuda_stream>>>(
                batched_loss_ptr, static_cast<Tinput *>(loss->DataPtr()), bs);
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
    int target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int tid = threadIdx.x;
  const int idx = blockIdx.x;

  if (idx >= bs) {
    return;
  }

  const size_t idx_base = idx * num_classes;

  if (tid == 0) {
    shared.target_class = static_cast<int>(target_ptr[idx]);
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
  const int target = shared.target_class;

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

        bool handled = false;
        if constexpr (std::is_same_v<Tinput, float>) {
          if (num_classes <= 1024) {
            constexpr int kThreadsPerBlock = 128;
            const int log2 = Log2Ceil(num_classes);
            const int warp_size = std::min(1 << log2, 32);
            const int rows_per_block =
                std::max(1, kThreadsPerBlock / warp_size);
            const int grid = (bs + rows_per_block - 1) / rows_per_block;
            CrossEntropyWarpBackwardKernel<Ttarget>
                <<<grid, dim3(warp_size, rows_per_block), 0, cuda_stream>>>(
                    input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                    num_classes, warp_size, rows_per_block,
                    static_cast<float>(bs));
            handled = true;
          }
        }
        if (!handled) {
          CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                  num_classes);
        }
      },
      "CUDA CrossEntropyBackward");

  return {grad_input};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
