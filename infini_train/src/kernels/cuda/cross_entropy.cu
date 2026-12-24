#include <algorithm>
#include <cmath>
#include <cstdint>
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
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType,
          typename LossType = InputType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, LossType *__restrict__ loss_ptr,
    int bs, int num_classes, float2 *stats = nullptr) {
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
  const size_t base = static_cast<size_t>(sample_idx) * num_classes;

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
    if (stats)
      stats[sample_idx] = make_float2(shared.max_logit, 1.0f / shared.sum_exp);
    loss_ptr[sample_idx] = logf(shared.sum_exp) - target_val;
  }
}

template <typename T>
__global__ void MeanLoss(const T *rows, int count, T *loss) {
  using Reduce = cub::BlockReduce<double, 256>;
  __shared__ typename Reduce::TempStorage temp;
  double sum = 0;
  for (int64_t row = threadIdx.x; row < count; row += blockDim.x) {
    sum += common::cuda::Cast<float>(rows[row]);
  }
  double total = Reduce(temp).Sum(sum);
  if (threadIdx.x == 0)
    loss[0] = common::cuda::Cast<T>(static_cast<float>(total / count));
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

        auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             input->Dtype(), device);
        MeanLoss<<<1, 256, 0, cuda_stream>>>(
            batched_loss_ptr, bs, static_cast<Tinput *>(loss->DataPtr()));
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

        CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                num_classes);
      },
      "CUDA CrossEntropyBackward");

  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> BFloat16ProjectionLossForward(
    const std::shared_ptr<Tensor> &logits,
    const std::shared_ptr<Tensor> &target) {
  CHECK(logits->Dtype() == DataType::kBFLOAT16);
  CHECK_GE(logits->Dims().size(), 2);
  const auto width = logits->Dims().back();
  CHECK_GT(width, 0);
  CHECK_LE(width, std::numeric_limits<int>::max());
  const auto rows = logits->NumElements() / width;
  CHECK_GT(rows, 0);
  CHECK_LE(rows, std::numeric_limits<int>::max());
  CHECK_EQ(target->NumElements(), rows);
  const auto device = logits->GetDevice();
  CHECK(target->GetDevice() == device);
  auto stats = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(rows), 2}, DataType::kFLOAT32,
      device);
  auto losses =
      std::make_shared<Tensor>(target->Dims(), DataType::kFLOAT32, device);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, device);
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
      target->Dtype(),
      [&]<typename I>() {
        CrossEntropyForwardKernel<256, I, __nv_bfloat16, float>
            <<<rows, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(logits->DataPtr()),
                static_cast<const I *>(target->DataPtr()),
                static_cast<float *>(losses->DataPtr()), rows, width,
                static_cast<float2 *>(stats->DataPtr()));
      },
      "Projection loss targets");
  MeanLoss<<<1, 256, 0, stream>>>(static_cast<const float *>(losses->DataPtr()),
                                  rows, static_cast<float *>(mean->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return {mean, stats};
}

template <typename I, int Pack>
__global__ void ProjectionLossGrad(const __nv_bfloat16 *logits,
                                   const I *targets, const float2 *stats,
                                   const float *upstream, int width, int rows,
                                   __nv_bfloat16 *gradient) {
  const int64_t col =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * Pack;
  if (col >= width) return;
  const int row = blockIdx.y;
  // Large batches may have more rows than the grid Y dimension.
  for (int64_t r = row; r < rows; r += gridDim.y) {
    const size_t i = static_cast<size_t>(r) * width + col;
    const auto stat = stats[r];
    auto derivative = [&](float x, int64_t c) {
      const float prob = expf(x - stat.x) * stat.y;
      return (prob - (c == targets[r])) * (1.0f / rows) * upstream[0];
    };
    if constexpr (Pack == 2) {
      const float2 values = __bfloat1622float2(
          *reinterpret_cast<const nv_bfloat162 *>(logits + i));
      *reinterpret_cast<nv_bfloat162 *>(gradient + i) = __floats2bfloat162_rn(
          derivative(values.x, col), derivative(values.y, col + 1));
    } else {
      gradient[i] =
          __float2bfloat16(derivative(__bfloat162float(logits[i]), col));
    }
  }
}

std::shared_ptr<Tensor> BFloat16ProjectionLossBackwardWithReuse(
    const std::shared_ptr<Tensor> &logits,
    const std::shared_ptr<Tensor> &target, const std::shared_ptr<Tensor> &stats,
    const std::shared_ptr<Tensor> &grad, bool reuse) {
  const auto device = logits->GetDevice();
  CHECK(grad->Dims().empty() && grad->Dtype() == DataType::kFLOAT32);
  // Each lane reads exactly the element it writes. Row statistics have
  // already been computed, so the private logits can become dLogits.
  auto result = reuse ? logits->Detach()
                      : std::make_shared<Tensor>(logits->Dims(),
                                                 DataType::kBFLOAT16, device);
  if (reuse) result->MarkModified();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int width = logits->Dims().back();
  const int rows = target->NumElements();
  const bool paired =
      width % 2 == 0 &&
      reinterpret_cast<uintptr_t>(logits->DataPtr()) % alignof(nv_bfloat162) ==
          0;
  core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
      target->Dtype(),
      [&]<typename I>() {
        auto launch = [&]<int Pack>() {
          dim3 grid((static_cast<size_t>(width) / Pack + 255) / 256,
                    std::min(rows, 65535));
          ProjectionLossGrad<I, Pack><<<grid, 256, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(logits->DataPtr()),
              static_cast<const I *>(target->DataPtr()),
              static_cast<const float2 *>(stats->DataPtr()),
              static_cast<const float *>(grad->DataPtr()), width, rows,
              static_cast<__nv_bfloat16 *>(result->DataPtr()));
        };
        if (paired)
          launch.template operator()<2>();
        else
          launch.template operator()<1>();
      },
      "Projection loss gradient");
  CUDA_CHECK(cudaGetLastError());
  return result;
}
std::shared_ptr<Tensor> BFloat16ProjectionLossBackward(
    const std::shared_ptr<Tensor> &logits,
    const std::shared_ptr<Tensor> &target, const std::shared_ptr<Tensor> &stats,
    const std::shared_ptr<Tensor> &grad) {
  return BFloat16ProjectionLossBackwardWithReuse(logits, target, stats, grad,
                                                 false);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(BFloat16ProjectionLossForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(BFloat16ProjectionLossBackward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(BFloat16ProjectionLossBackwardWithReuse)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
