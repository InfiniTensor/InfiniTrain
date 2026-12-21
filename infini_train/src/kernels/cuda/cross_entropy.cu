#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 65535;
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();
constexpr float kQuietNaN = std::numeric_limits<float>::quiet_NaN();

template <int kBlockSize>
struct RowStats {
  float max_logit;
  float sum_exp;
  typename cub::BlockReduce<float, kBlockSize>::TempStorage reduce;
};

template <int kBlockSize, typename InputType>
__device__ void ComputeRowStats(const InputType *row, int64_t num_classes,
                                RowStats<kBlockSize> &shared) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  float thread_max = kNegativeInfinity;
  for (int64_t i = threadIdx.x; i < num_classes; i += kBlockSize) {
    thread_max = fmaxf(thread_max, common::cuda::Cast<float>(row[i]));
  }
  const float block_max =
      BlockReduce(shared.reduce).Reduce(thread_max, CubMaxOp());
  if (threadIdx.x == 0) shared.max_logit = block_max;
  __syncthreads();

  float thread_sum = 0.0f;
  for (int64_t i = threadIdx.x; i < num_classes; i += kBlockSize) {
    thread_sum += expf(common::cuda::Cast<float>(row[i]) - shared.max_logit);
  }
  const float block_sum = BlockReduce(shared.reduce).Sum(thread_sum);
  if (threadIdx.x == 0) shared.sum_exp = block_sum;
  __syncthreads();
}

template <int kBlockSize, typename TargetType, typename InputType,
          typename LossType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, LossType *__restrict__ loss_ptr,
    int64_t bs, int64_t num_classes) {
  __shared__ RowStats<kBlockSize> shared;
  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(num_classes);
    ComputeRowStats(input_ptr + base, num_classes, shared);
    if (threadIdx.x == 0) {
      const size_t target_class = static_cast<size_t>(target_ptr[sample_idx]);
      const float target_val =
          target_class < static_cast<size_t>(num_classes)
              ? common::cuda::Cast<float>(input_ptr[base + target_class]) -
                    shared.max_logit
              : kQuietNaN;
      loss_ptr[sample_idx] =
          common::cuda::Cast<LossType>(logf(shared.sum_exp) - target_val);
    }
    __syncthreads();
  }
}

template <int kBlockSize, typename InputType>
__global__ void CrossEntropyMeanKernel(const InputType *batched_loss_ptr,
                                       InputType *loss_ptr, int64_t bs) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage reduce;
  double thread_sum = 0.0;
  for (int64_t i = threadIdx.x; i < bs; i += kBlockSize) {
    thread_sum +=
        static_cast<double>(common::cuda::Cast<float>(batched_loss_ptr[i]));
  }
  const double loss_sum = BlockReduce(reduce).Sum(thread_sum);
  if (threadIdx.x == 0) {
    loss_ptr[0] = common::cuda::Cast<InputType>(
        static_cast<float>(loss_sum / static_cast<double>(bs)));
  }
}

template <int kBlockSize, typename TargetType, typename InputType,
          typename GradType, typename InputGradType>
__global__ void CrossEntropyBackwardKernel(
    const InputType *input_ptr, InputGradType *input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const GradType *__restrict__ output_grad_ptr, int64_t bs,
    int64_t num_classes) {
  __shared__ RowStats<kBlockSize> shared;
  const float inv_bs = 1.0f / bs;
  const float output_grad = common::cuda::Cast<float>(output_grad_ptr[0]);
  for (int64_t idx = blockIdx.x; idx < bs; idx += gridDim.x) {
    const size_t idx_base =
        static_cast<size_t>(idx) * static_cast<size_t>(num_classes);
    ComputeRowStats(input_ptr + idx_base, num_classes, shared);
    const float scale = 1.0f / shared.sum_exp;
    const int64_t target_class = static_cast<int64_t>(target_ptr[idx]);
    const bool valid = target_class >= 0 && target_class < num_classes;
    for (int64_t i = threadIdx.x; i < num_classes; i += kBlockSize) {
      const size_t global_idx = idx_base + static_cast<size_t>(i);
      const float exp_val = expf(
          common::cuda::Cast<float>(input_ptr[global_idx]) - shared.max_logit);
      input_grad_ptr[global_idx] = common::cuda::Cast<InputGradType>(
          valid ? (exp_val * scale - (i == target_class)) * inv_bs * output_grad
                : kQuietNaN);
    }
    __syncthreads();
  }
}
// Explicit low-precision calls keep their original sample and gradient
// rounding. Under autocast the loss is FP32 and the final input gradient
// is rounded exactly once to the original logits dtype.
template <bool autocast>
using LogitTypes =
    std::conditional_t<autocast, DataTypeList<DataType::kBFLOAT16>,
                       DataTypeList<INFINI_ALL_FLOATING_TYPES>>;

template <bool autocast>
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_EQ(target->NumElements(), bs);
  CHECK(bs == 0 || num_classes > 0);
  const auto device = input->GetDevice();
  const auto loss_dtype = autocast ? DataType::kFLOAT32 : input->Dtype();
  auto batched_output =
      std::make_shared<Tensor>(std::vector<int64_t>{bs}, loss_dtype, device);
  auto loss =
      std::make_shared<Tensor>(std::vector<int64_t>{}, loss_dtype, device);
  const int num_blocks = static_cast<int>(std::min<int64_t>(bs, kMaxBlocks));
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               LogitTypes<autocast>>(
      {target->Dtype(), input->Dtype()},
      [&]<typename Ttarget, typename Tinput>() {
        using Loss = std::conditional_t<autocast, float, Tinput>;
        auto *batched_loss_ptr = static_cast<Loss *>(batched_output->DataPtr());
        if (num_blocks > 0) {
          CrossEntropyForwardKernel<kThreads>
              <<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const Tinput *>(input->DataPtr()),
                  static_cast<const Ttarget *>(target->DataPtr()),
                  batched_loss_ptr, bs, num_classes);
          CUDA_CHECK(cudaGetLastError());
        }
        CrossEntropyMeanKernel<kThreads><<<1, kThreads, 0, cuda_stream>>>(
            batched_loss_ptr, static_cast<Loss *>(loss->DataPtr()), bs);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA CrossEntropyForward");
  return loss;
}

template <bool autocast>
std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &target,
                                 const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_EQ(target->NumElements(), bs);
  CHECK_EQ(grad_output->Dims().size(), 0);
  const auto grad_dtype = autocast ? input->Dtype() : grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_dtype,
                                             grad_output->GetDevice());
  if (bs == 0 || num_classes == 0) return grad_input;

  const int num_blocks = static_cast<int>(std::min<int64_t>(bs, kMaxBlocks));
  const auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               LogitTypes<autocast>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input->Dtype(), grad_output->Dtype()},
      [&]<typename Ttarget, typename Tinput, typename Tgrad>() {
        using InputGrad = std::conditional_t<autocast, Tinput, Tgrad>;
        CrossEntropyBackwardKernel<kThreads>
            <<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const Tinput *>(input->DataPtr()),
                static_cast<InputGrad *>(grad_input->DataPtr()),
                static_cast<const Ttarget *>(target->DataPtr()),
                static_cast<const Tgrad *>(grad_output->DataPtr()), bs,
                num_classes);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA CrossEntropyBackward");
  return grad_input;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name, implementation) \
  REGISTER_KERNEL_WITH_CAPABILITIES(                                    \
      infini_train::Device::DeviceType::kCUDA, kernel_name,             \
      infini_train::kernels::cuda::implementation, false, false)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward, Forward<false>)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward, Backward<false>)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyAutocastForward, Forward<true>)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyAutocastBackward, Backward<true>)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
