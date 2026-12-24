#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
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

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, InputType *__restrict__ loss_ptr,
    int64_t bs, int64_t num_classes) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    int64_t target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int tid = threadIdx.x;
  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(num_classes);

    if (tid == 0) {
      shared.target_class = static_cast<int64_t>(target_ptr[sample_idx]);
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
      thread_sum += expf(common::cuda::Cast<float>(input_ptr[base + i]) -
                         shared.max_logit);
    }
    const float block_sum =
        cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
    if (tid == 0) {
      shared.sum_exp = block_sum;
    }
    __syncthreads();

    // calculate the loss
    if (tid == 0) {
      const int64_t target_class = shared.target_class;
      if (target_class >= 0 && target_class < num_classes) {
        const float target_val =
            common::cuda::Cast<float>(
                input_ptr[base + static_cast<size_t>(target_class)]) -
            shared.max_logit;
        loss_ptr[sample_idx] =
            common::cuda::Cast<InputType>(logf(shared.sum_exp) - target_val);
      } else {
        loss_ptr[sample_idx] = common::cuda::Cast<InputType>(nanf(""));
      }
    }
    __syncthreads();
  }
}

template <size_t BLOCK_SIZE, typename InputType>
__global__ void ReduceMeanLossKernel(const InputType *__restrict__ batched_loss,
                                     InputType *__restrict__ output_loss,
                                     int64_t bs) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  double local_sum = 0.0;
  for (int64_t i = threadIdx.x; i < bs; i += BLOCK_SIZE) {
    local_sum += common::cuda::Cast<double>(batched_loss[i]);
  }
  const double total_sum = BlockReduce(temp_storage).Sum(local_sum);
  if (threadIdx.x == 0) {
    const double mean = total_sum / static_cast<double>(bs);
    output_loss[0] = common::cuda::Cast<InputType>(mean);
  }
}

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  CHECK_GT(bs, 0);
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_GT(num_classes, 0);
  CHECK(target->GetDevice() == input->GetDevice())
      << "CrossEntropyForward: target and input must be on the same device";
  CHECK_EQ(static_cast<int64_t>(target->NumElements()), bs);

  const auto device = input->GetDevice();
  auto batched_output = std::make_shared<Tensor>(std::vector<int64_t>{bs},
                                                 input->Dtype(), device);
  auto loss =
      std::make_shared<Tensor>(std::vector<int64_t>{}, input->Dtype(), device);

  constexpr int threads_per_block = 256;
  const unsigned int num_blocks =
      static_cast<unsigned int>(std::min<int64_t>(bs, 65535));
  const cudaStream_t cuda_stream = core::cuda::GetCudaStream(device);

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(target->DataPtr());
        const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
        Tinput *batched_loss_ptr =
            static_cast<Tinput *>(batched_output->DataPtr());
        Tinput *loss_ptr = static_cast<Tinput *>(loss->DataPtr());

        CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, bs, num_classes);
        ReduceMeanLossKernel<threads_per_block, Tinput>
            <<<1, threads_per_block, 0, cuda_stream>>>(batched_loss_ptr,
                                                       loss_ptr, bs);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA CrossEntropyForward");

  return loss;
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyBackwardKernel(
    const InputType *__restrict__ input_ptr,
    InputType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const void *__restrict__ output_grad_ptr, bool grad_out_is_fp32, int64_t bs,
    int64_t num_classes) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    int64_t target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int tid = threadIdx.x;
  const float grad_out_val =
      grad_out_is_fp32
          ? static_cast<const float *>(output_grad_ptr)[0]
          : common::cuda::Cast<float>(
                static_cast<const InputType *>(output_grad_ptr)[0]);
  const float bs_f = static_cast<float>(bs);

  for (int64_t idx = blockIdx.x; idx < bs; idx += gridDim.x) {
    const size_t idx_base =
        static_cast<size_t>(idx) * static_cast<size_t>(num_classes);

    if (tid == 0) {
      shared.target_class = static_cast<int64_t>(target_ptr[idx]);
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

    // calculate the gradient using exact division for 0-ULP parity on
    // non-power-of-2 batch sizes
    const float sum_exp = shared.sum_exp;
    const int64_t target = shared.target_class;
    const bool valid_target = (target >= 0 && target < num_classes);

    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
      const size_t global_idx = idx_base + static_cast<size_t>(i);
      if (valid_target) {
        const float exp_val =
            expf(common::cuda::Cast<float>(input_ptr[global_idx]) -
                 shared.max_logit);
        const float prob = exp_val / sum_exp;
        input_grad_ptr[global_idx] = common::cuda::Cast<InputType>(
            grad_out_val * (prob - (i == target ? 1.0f : 0.0f)) / bs_f);
      } else {
        input_grad_ptr[global_idx] = common::cuda::Cast<InputType>(nanf(""));
      }
    }
    __syncthreads();
  }
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  CHECK_GT(bs, 0);
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_GT(num_classes, 0);
  CHECK_EQ(grad_output->Dims().size(), 0u);
  CHECK(target->GetDevice() == input->GetDevice())
      << "CrossEntropyBackward: target and input must be on the same device";
  CHECK(grad_output->GetDevice() == input->GetDevice())
      << "CrossEntropyBackward: grad_output and input must be on the same "
         "device";
  CHECK_EQ(static_cast<int64_t>(target->NumElements()), bs);

  const auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, input->Dtype(), device);

  const bool same_dtype = (grad_output->Dtype() == input->Dtype());
  const bool grad_out_is_fp32 =
      (grad_output->Dtype() == DataType::kFLOAT32) || !same_dtype;
  std::shared_ptr<Tensor> grad_out_holder = grad_output;
  if (!same_dtype && grad_output->Dtype() != DataType::kFLOAT32) {
    grad_out_holder =
        std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
  }

  constexpr int threads_per_block = 256;
  const unsigned int num_blocks =
      static_cast<unsigned int>(std::min<int64_t>(bs, 65535));
  const cudaStream_t cuda_stream = core::cuda::GetCudaStream(device);

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        // One sample block writes all of its num_classes gradient elements; no
        // Fill is needed.
        const void *output_grad_ptr = grad_out_holder->DataPtr();
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(target->DataPtr());
        const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
        Tinput *input_grad_ptr = static_cast<Tinput *>(grad_input->DataPtr());

        CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, input_grad_ptr, target_ptr, output_grad_ptr,
                grad_out_is_fp32, bs, num_classes);
        CUDA_CHECK(cudaGetLastError());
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
