#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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
    int bs, int num_classes, float *__restrict__ stats) {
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
  for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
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
  for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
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
    const size_t target = static_cast<size_t>(shared.target_class);
    if (stats) {
      const size_t offset = static_cast<size_t>(sample_idx) * 2;
      stats[offset] = shared.max_logit;
      stats[offset + 1] =
          target < num_classes ? 1.f / shared.sum_exp : nanf("");
    }
    if (target >= num_classes) {
      // Never read a logit outside the row for a malformed label.
      loss_ptr[sample_idx] = common::cuda::Cast<LossType>(nanf(""));
      return;
    }
    const float target_val =
        common::cuda::Cast<float>(input_ptr[base + target]) - shared.max_logit;
    loss_ptr[sample_idx] = logf(shared.sum_exp) - target_val;
  }
}

template <size_t BLOCK_SIZE, typename T>
__global__ void ReduceLossMeanKernel(const T *__restrict__ batched_loss,
                                     T *__restrict__ mean_out, int bs) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  double thread_sum = 0.0;
  for (int64_t i = threadIdx.x; i < bs; i += BLOCK_SIZE) {
    thread_sum +=
        static_cast<double>(common::cuda::Cast<float>(batched_loss[i]));
  }
  const double total = BlockReduce(temp_storage).Sum(thread_sum);
  if (threadIdx.x == 0) {
    const float loss_mean = static_cast<float>(total / static_cast<double>(bs));
    mean_out[0] = common::cuda::Cast<T>(loss_mean);
  }
}

namespace {
using Ptr = std::shared_ptr<Tensor>;
constexpr int kThreads = 256;

void CheckRows(const Tensor &logits, const Tensor &target) {
  CHECK_GE(logits.Dims().size(), 2);
  CHECK_GT(logits.Dims().back(), 0);
  CHECK_LE(logits.Dims().back(), std::numeric_limits<int>::max());
  CHECK_LE(target.NumElements(), std::numeric_limits<int>::max());
  CHECK_EQ(target.NumElements(), logits.NumElements() / logits.Dims().back());
}

cudaStream_t LossStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

template <bool Compact>
std::pair<Ptr, Ptr> CrossEntropyForwardImpl(const Ptr &logits,
                                            const Ptr &target) {
  CheckRows(*logits, *target);
  const int rows = target->NumElements();
  const int width = logits->Dims().back();
  const auto device = logits->GetDevice();
  const auto stream = LossStream(device);
  const auto dtype = Compact ? DataType::kFLOAT32 : logits->Dtype();
  auto allocate = [device, dtype](std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(shape, dtype, device);
  };
  auto loss = allocate({});
  auto per_row = allocate({rows});
  auto stats = Compact ? allocate({rows, 2}) : nullptr;
  using LogitTypes =
      std::conditional_t<Compact,
                         DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
                         DataTypeList<INFINI_ALL_FLOATING_TYPES>>;
  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               LogitTypes>(
      {target->Dtype(), logits->Dtype()},
      [=]<typename Label, typename Logit>() {
        using Loss = std::conditional_t<Compact, float, Logit>;
        auto *values = static_cast<Loss *>(per_row->DataPtr());
        if (rows > 0) {
          CrossEntropyForwardKernel<kThreads, Label, Logit>
              <<<rows, kThreads, 0, stream>>>(
                  static_cast<const Logit *>(logits->DataPtr()),
                  static_cast<const Label *>(target->DataPtr()), values, rows,
                  width,
                  stats ? static_cast<float *>(stats->DataPtr()) : nullptr);
          CUDA_CHECK(cudaGetLastError());
        }
        // Keep the original FP64 device reduction in both paths.
        ReduceLossMeanKernel<kThreads, Loss><<<1, kThreads, 0, stream>>>(
            values, static_cast<Loss *>(loss->DataPtr()), rows);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA CrossEntropyForward");
  return {loss, stats};
}
}  // namespace

Ptr CrossEntropyForward(const Ptr &input, const Ptr &target) {
  return CrossEntropyForwardImpl<false>(input, target).first;
}

std::pair<Ptr, Ptr> CompactCrossEntropyForward(const Ptr &logits,
                                               const Ptr &target) {
  return CrossEntropyForwardImpl<true>(logits, target);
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

  const size_t idx_base = static_cast<size_t>(idx) * num_classes;

  if (tid == 0) {
    shared.target_class = target_ptr[idx];
  }
  __syncthreads();

  // calculate the max
  float thread_max = kNegativeInfinity;
  for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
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
  for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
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
  const int64_t target = shared.target_class;
  const float scale =
      target >= 0 && target < num_classes ? 1.0f / shared.sum_exp : nanf("");

  for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
    const size_t global_idx = idx_base + i;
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
  CheckRows(*input, *target);
  const int bs = target->NumElements();
  const int num_classes = input->Dims().back();

  auto input_casted = std::make_shared<Tensor>(input->To(grad_output->Dtype()));

  CHECK_EQ(grad_output->Dims().size(), 0);
  auto grad_input = std::make_shared<Tensor>(
      input_casted->Dims(), input_casted->Dtype(), grad_output->GetDevice());

  const auto stream = LossStream(input->GetDevice());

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

        if (bs > 0) {
          CrossEntropyBackwardKernel<kThreads, Ttarget, Tinput>
              <<<bs, kThreads, 0, stream>>>(input_ptr, input_grad_ptr,
                                            target_ptr, output_grad_ptr, bs,
                                            num_classes);
          CUDA_CHECK(cudaGetLastError());
        }
      },
      "CUDA CrossEntropyBackward");

  return {grad_input};
}

namespace {

// Logits stay in their original dtype. Only the max and reciprocal sum
// per row survive forward. Each thread computes a disjoint dLogits tile.
template <typename Label, typename Logit, typename Grad>
__global__ void CompactCrossEntropyGradKernel(
    const Logit *logits, const Label *target, const float *stats,
    const float *grad_output, Grad *grad_input, int rows, int width) {
  const size_t row = blockIdx.x;
  const size_t base = row * width;
  const float row_max = stats[row * 2];
  const float scale = stats[row * 2 + 1];
  const int64_t label = target[row];
  const float inv_rows = 1.f / rows;
  for (int64_t i = blockIdx.y * blockDim.x + threadIdx.x; i < width;
       i += gridDim.y * blockDim.x) {
    const float x = common::cuda::Cast<float>(logits[base + i]);
    const float p = expf(x - row_max) * scale;
    grad_input[base + i] = common::cuda::Cast<Grad>((p - (i == label)) *
                                                    inv_rows * grad_output[0]);
  }
}

}  // namespace

Ptr CompactCrossEntropyBackward(const Ptr &logits, const Ptr &target,
                                const Ptr &stats, const Ptr &grad_output,
                                bool fuse_cast) {
  CheckRows(*logits, *target);
  const int rows = target->NumElements();
  const int width = logits->Dims().back();
  CHECK(stats->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(stats->NumElements(), static_cast<size_t>(rows) * 2);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dims().empty());
  CHECK(!fuse_cast || logits->Dtype() == DataType::kBFLOAT16);
  const auto device = logits->GetDevice();
  const auto stream = LossStream(device);
  const auto dtype = fuse_cast ? DataType::kBFLOAT16 : DataType::kFLOAT32;
  auto grad = std::make_shared<Tensor>(logits->Dims(), dtype, device);
  if (rows == 0) {
    return grad;
  }
  const dim3 grid(rows, std::min(32, 1 + (width - 1) / 4096));
  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kUINT8, DataType::kINT64>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {target->Dtype(), logits->Dtype(), dtype},
      [=]<typename Label, typename Logit, typename Grad>() {
        CompactCrossEntropyGradKernel<<<grid, kThreads, 0, stream>>>(
            static_cast<const Logit *>(logits->DataPtr()),
            static_cast<const Label *>(target->DataPtr()),
            static_cast<const float *>(stats->DataPtr()),
            static_cast<const float *>(grad_output->DataPtr()),
            static_cast<Grad *>(grad->DataPtr()), rows, width);
      },
      "CUDA CompactCrossEntropyBackward");
  CUDA_CHECK(cudaGetLastError());
  return grad;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CompactCrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CompactCrossEntropyBackward)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
