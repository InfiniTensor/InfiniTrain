#include "infini_train/include/autograd/dropout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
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
__device__ __forceinline__ float HashUniform01(uint64_t seed, uint64_t idx) {
  uint64_t x = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31);
  return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

template <typename T>
__global__ void DropoutForwardKernel(const T *__restrict__ input,
                                     T *__restrict__ output,
                                     uint8_t *__restrict__ mask, float p,
                                     float scale, uint64_t seed,
                                     const int64_t *__restrict__ seed_dev_ptr,
                                     size_t num_elements) {
  const uint64_t eff_seed = (seed_dev_ptr != nullptr)
                                ? (static_cast<uint64_t>(*seed_dev_ptr) + seed)
                                : seed;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    const bool keep = HashUniform01(eff_seed, static_cast<uint64_t>(idx)) >= p;
    mask[idx] = keep ? uint8_t{1} : uint8_t{0};
    output[idx] = keep ? common::cuda::Cast<T>(
                             common::cuda::Cast<float>(input[idx]) * scale)
                       : common::cuda::Cast<T>(0.0f);
  }
}

template <typename T>
__global__ void DropoutBackwardKernel(const T *__restrict__ grad_output,
                                      const uint8_t *__restrict__ mask,
                                      T *__restrict__ grad_input, float scale,
                                      size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    grad_input[idx] =
        mask[idx] != 0
            ? common::cuda::Cast<T>(
                  common::cuda::Cast<float>(grad_output[idx]) * scale)
            : common::cuda::Cast<T>(0.0f);
  }
}
}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DropoutForward(
    const std::shared_ptr<Tensor> &input, float p) {
  CHECK_GE(p, 0.0f);
  CHECK_LE(p, 1.0f);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  auto mask = std::make_shared<Tensor>(input->Dims(), DataType::kUINT8,
                                       input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return {output, mask};
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (p == 0.0f) {
    output->CopyFrom(*input);
    CUDA_CHECK(cudaMemsetAsync(mask->DataPtr(), 1, num_elements, cuda_stream));
    return {output, mask};
  }
  if (p >= 1.0f) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          CUDA_CHECK(cudaMemsetAsync(output->DataPtr(), 0,
                                     num_elements * sizeof(T), cuda_stream));
        },
        "CUDA DropoutForwardZero");
    CUDA_CHECK(cudaMemsetAsync(mask->DataPtr(), 0, num_elements, cuda_stream));
    return {output, mask};
  }

  const float scale = 1.0f / (1.0f - p);
  const auto graph_seed_tensor =
      infini_train::autograd::GetDropoutGraphSeedTensor();
  const int64_t *seed_dev_ptr = nullptr;
  uint64_t seed = 0;
  if (graph_seed_tensor && graph_seed_tensor->GetDevice() == device &&
      graph_seed_tensor->Dtype() == DataType::kINT64) {
    seed_dev_ptr = static_cast<const int64_t *>(graph_seed_tensor->DataPtr());
    seed = infini_train::autograd::NextDropoutGraphSeedOffset();
  } else {
    seed = infini_train::autograd::NextDropoutSeed();
  }

  const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        DropoutForwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<uint8_t *>(mask->DataPtr()), p, scale, seed,
            seed_dev_ptr, num_elements);
      },
      "CUDA DropoutForward");
  return {output, mask};
}

std::shared_ptr<Tensor> DropoutBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &mask, float p) {
  CHECK_EQ(grad_output->NumElements(), mask->NumElements());
  CHECK_EQ(static_cast<int>(mask->Dtype()), static_cast<int>(DataType::kUINT8));
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (p >= 1.0f) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
          CUDA_CHECK(cudaMemsetAsync(grad_input->DataPtr(), 0,
                                     num_elements * sizeof(T), cuda_stream));
        },
        "CUDA DropoutBackwardZero");
    return grad_input;
  }

  const float scale = (p == 0.0f) ? 1.0f : (1.0f / (1.0f - p));
  const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        DropoutBackwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const uint8_t *>(mask->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), scale, num_elements);
      },
      "CUDA DropoutBackward");
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_DROPOUT_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_DROPOUT_KERNEL(DropoutForward)
REGISTER_CUDA_DROPOUT_KERNEL(DropoutBackward)

#undef REGISTER_CUDA_DROPOUT_KERNEL
