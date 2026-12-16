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

// Use one warp per short row. Preserve the log-softmax rounding boundary
// before differentiating the mean negative log likelihood.
template <typename TargetType, typename InputType>
__global__ void ShortCrossEntropyBackwardKernel(const InputType *logits,
                                                InputType *dx,
                                                const TargetType *labels,
                                                const InputType *dy, int rows,
                                                int classes) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const size_t idx = static_cast<size_t>(row) * classes + lane;
  const float x = lane < classes ? common::cuda::Cast<float>(logits[idx])
                                 : kNegativeInfinity;
  float maximum = x;
  for (int offset = 16; offset > 0; offset /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  }
  const float shifted = x - maximum;
  float sum = lane < classes ? expf(shifted) : 0.0f;
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  }
  if (lane < classes) {
    const float scale = common::cuda::Cast<float>(*dy) / rows;
    const float prob = expf(shifted - logf(sum));
    dx[idx] = common::cuda::Cast<InputType>(
        fmaf(prob, scale, lane == labels[row] ? -scale : 0.0f));
  }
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

template <size_t BLOCK_SIZE, typename InputType>
__global__ void CrossEntropyMeanReduceKernel(
    const InputType *__restrict__ batched_loss_ptr,
    InputType *__restrict__ loss_ptr, int bs) {
  __shared__
      typename cub::BlockReduce<double, BLOCK_SIZE>::TempStorage temp_storage;
  const int tid = threadIdx.x;
  double thread_sum = 0.0;
  for (int i = tid; i < bs; i += BLOCK_SIZE) {
    thread_sum +=
        static_cast<double>(common::cuda::Cast<float>(batched_loss_ptr[i]));
  }
  const double block_sum =
      cub::BlockReduce<double, BLOCK_SIZE>(temp_storage).Sum(thread_sum);
  if (tid == 0) {
    const double mean = bs > 0 ? block_sum / static_cast<double>(bs) : 0.0;
    loss_ptr[0] = common::cuda::Cast<InputType>(static_cast<float>(mean));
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
        CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, bs, num_classes);

        auto loss = std::make_shared<Tensor>(
            std::vector<int64_t>{}, input->Dtype(), input->GetDevice());
        Tinput *loss_ptr = static_cast<Tinput *>(loss->DataPtr());
        CrossEntropyMeanReduceKernel<threads_per_block, Tinput>
            <<<1, threads_per_block, 0, cuda_stream>>>(batched_loss_ptr,
                                                       loss_ptr, bs);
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

        if (num_classes <= 32) {
          constexpr int kRows = threads_per_block / 32;
          ShortCrossEntropyBackwardKernel<<<
              (bs + kRows - 1) / kRows, threads_per_block, 0, cuda_stream>>>(
              input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
              num_classes);
          return;
        }
        CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                num_classes);
      },
      "CUDA CrossEntropyBackward");

  return {grad_input};
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void AccumulateClassificationStatsKernel(
    const InputType *__restrict__ logits, const TargetType *__restrict__ target,
    const float *__restrict__ loss, float *__restrict__ stats, int64_t bs,
    int64_t num_classes) {
  __shared__ typename cub::BlockReduce<int, BLOCK_SIZE>::TempStorage reduce;
  int local_correct = 0;
  for (int64_t i = threadIdx.x; i < bs; i += BLOCK_SIZE) {
    const InputType *row = logits + i * num_classes;
    int64_t pred = 0;
    float best = common::cuda::Cast<float>(row[0]);
    for (int64_t c = 1; c < num_classes; ++c) {
      const float val = common::cuda::Cast<float>(row[c]);
      if (val > best) {
        best = val;
        pred = c;
      }
    }
    if (pred == static_cast<int64_t>(target[i])) {
      ++local_correct;
    }
  }
  const int block_correct =
      cub::BlockReduce<int, BLOCK_SIZE>(reduce).Sum(local_correct);
  if (threadIdx.x == 0) {
    stats[0] += loss[0] * static_cast<float>(bs);
    stats[1] += static_cast<float>(block_correct);
  }
}

void AccumulateClassificationStats(const std::shared_ptr<Tensor> &logits,
                                   const std::shared_ptr<Tensor> &target,
                                   const std::shared_ptr<Tensor> &loss,
                                   const std::shared_ptr<Tensor> &stats) {
  const auto &dims = logits->Dims();
  CHECK_EQ(dims.size(), 2U);
  const int64_t bs = dims[0];
  const int64_t num_classes = dims[1];
  CHECK_GT(num_classes, 0);
  CHECK_EQ(static_cast<int>(stats->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_GE(stats->NumElements(), 2U);

  auto loss_fp32 = loss->Dtype() == DataType::kFLOAT32
                       ? loss
                       : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));

  const auto device = logits->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr size_t kThreads = 256;
  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), logits->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        AccumulateClassificationStatsKernel<kThreads, Ttarget, Tinput>
            <<<1, kThreads, 0, cuda_stream>>>(
                static_cast<const Tinput *>(logits->DataPtr()),
                static_cast<const Ttarget *>(target->DataPtr()),
                static_cast<const float *>(loss_fp32->DataPtr()),
                static_cast<float *>(stats->DataPtr()), bs, num_classes);
      },
      "CUDA AccumulateClassificationStats");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(AccumulateClassificationStats)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
