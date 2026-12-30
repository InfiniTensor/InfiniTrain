#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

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
          typename LossType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, LossType *__restrict__ loss_ptr,
    int bs, int num_classes, float2 *row_stats) {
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
    if (row_stats) {
      row_stats[sample_idx] = make_float2(shared.max_logit, block_sum);
    }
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

// Match the original host reduction: FP64 sum in sample order, one rounding
// to FP32. Keep it on the current stream instead of synchronizing with the CPU.
__global__ void MeanLossKernel(const float *losses, float *loss, int rows) {
  double sum = 0.0;
  for (int row = 0; row < rows; ++row) {
    sum += static_cast<double>(losses[row]);
  }
  loss[0] = static_cast<float>(sum / static_cast<double>(rows));
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CrossEntropyForwardWithStats(const std::shared_ptr<Tensor> &input,
                             const std::shared_ptr<Tensor> &target) {
  CHECK_GE(input->Dims().size(), 2);
  const auto classes = input->Dims().back();
  CHECK_GT(classes, 0);
  CHECK_LE(classes, std::numeric_limits<int>::max());
  const auto rows = input->NumElements() / classes;
  CHECK_LE(rows, static_cast<size_t>(std::numeric_limits<int>::max()));
  CHECK_EQ(target->NumElements(), rows);

  const auto device = input->GetDevice();
  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();
  const int bs = static_cast<int>(rows);
  Tensor row_loss({bs}, DataType::kFLOAT32, device);
  auto stats = std::make_shared<Tensor>(std::vector<int64_t>{bs, 2},
                                        DataType::kFLOAT32, device);
  auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, device);
  auto *losses = static_cast<float *>(row_loss.DataPtr());
  if (bs != 0) {
    core::cuda::DispatchCudaFunc<
        DataTypeList<DataType::kUINT8, DataType::kINT64>,
        DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
        {target->Dtype(), input->Dtype()},
        [=]<typename Target, typename Input>() {
          CrossEntropyForwardKernel<256, Target, Input><<<bs, 256, 0, stream>>>(
              static_cast<const Input *>(input->DataPtr()),
              static_cast<const Target *>(target->DataPtr()), losses, bs,
              static_cast<int>(classes),
              static_cast<float2 *>(stats->DataPtr()));
        },
        "CUDA CrossEntropyForwardWithStats");
  }
  MeanLossKernel<<<1, 1, 0, stream>>>(
      losses, static_cast<float *>(loss->DataPtr()), bs);
  return {loss, stats};
}

// Multiple blocks can process one vocabulary row: its normalization is
// already known and each thread owns a disjoint range of gradient elements.
template <typename Target, typename Input, typename Output>
__global__ void CrossEntropyGradientFromStatsKernel(
    const Input *input, const Target *__restrict__ target,
    const float2 *__restrict__ stats, const float *grad_output,
    Output *grad_input, int rows, int classes) {
  const int row = blockIdx.x;
  const float2 norm = stats[row];
  const float scale = 1.0f / norm.y;
  const float inv_rows = 1.0f / rows;
  const int label = static_cast<int>(target[row]);
  const size_t base = static_cast<size_t>(row) * classes;
  for (int64_t c = blockIdx.y * blockDim.x + threadIdx.x; c < classes;
       c += blockDim.x * gridDim.y) {
    const float val = expf(common::cuda::Cast<float>(input[base + c]) - norm.x);
    // Normalization is already saved. Each lane reads its own logit once
    // before replacing it. Round only after finishing the FP32 gradient.
    grad_input[base + c] = common::cuda::Cast<Output>(
        (val * scale - (c == label)) * inv_rows * grad_output[0]);
  }
}

template <bool Reuse>
std::shared_ptr<Tensor> CrossEntropyGradientFromStats(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &stats) {
  CHECK(grad_output->Dims().empty());
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  CHECK(stats->Dtype() == DataType::kFLOAT32);
  const auto device = input->GetDevice();
  auto grad = Reuse ? input->Detach()
                    : std::make_shared<Tensor>(input->Dims(),
                                               DataType::kFLOAT32, device);
  if (!input->NumElements()) {
    return grad;
  }
  const int classes = static_cast<int>(input->Dims().back());
  const int rows = static_cast<int>(target->NumElements());
  CHECK_EQ(stats->NumElements(), 2 * target->NumElements());
  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();
  const dim3 grid(rows, std::min(32, 1 + (classes - 1) / 256));
  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kUINT8, DataType::kINT64>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {target->Dtype(), input->Dtype()},
      [=]<typename Target, typename Input>() {
        using Output = std::conditional_t<Reuse, Input, float>;
        CrossEntropyGradientFromStatsKernel<<<grid, 256, 0, stream>>>(
            static_cast<const Input *>(input->DataPtr()),
            static_cast<const Target *>(target->DataPtr()),
            static_cast<const float2 *>(stats->DataPtr()),
            static_cast<const float *>(grad_output->DataPtr()),
            static_cast<Output *>(grad->DataPtr()), rows, classes);
      },
      "CUDA CrossEntropyBackwardWithStats");
  return grad;
}

std::shared_ptr<Tensor> CrossEntropyBackwardWithStats(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &stats) {
  return CrossEntropyGradientFromStats<false>(input, target, grad_output,
                                              stats);
}

// Dispatcher::Call passes the handles by value to its type-erased entry.
std::shared_ptr<Tensor> CrossEntropyBackwardReuseLogits(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> target,
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> stats) {
  return CrossEntropyGradientFromStats<true>(input, target, grad_output, stats);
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
        // FIXME(dcj): Replace the host FP64 accumulation below with a GPU FP32
        // hierarchical reduction to remove the D2H/H2D transfers and host
        // synchronization.
        CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, bs, num_classes,
                nullptr);

        auto loss_cpu = batched_output->To(Device());
        auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             input->Dtype(), Device());
        auto loss_cpu_typed_ptr =
            static_cast<const Tinput *>(loss_cpu.DataPtr());
        const double loss_sum = std::accumulate(
            loss_cpu_typed_ptr, loss_cpu_typed_ptr + bs, 0.0,
            [](double acc, const Tinput &val) {
              return acc + static_cast<double>(common::cuda::Cast<float>(val));
            });
        const float loss_mean =
            static_cast<float>(loss_sum / static_cast<double>(bs));
        static_cast<Tinput *>(loss->DataPtr())[0] = loss_mean;

        return std::make_shared<Tensor>(loss->To(input->GetDevice()));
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
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForwardWithStats)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackwardWithStats)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackwardReuseLogits)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
