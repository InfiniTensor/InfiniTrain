#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

__global__ void EmbeddingForwardVec4Kernel(const int64_t *__restrict__ input,
                                           uint4 *__restrict__ output,
                                           const uint4 *__restrict__ weight,
                                           int64_t num_tokens, int64_t vec_dim,
                                           int64_t vocab_size) {
  for (int64_t token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const int64_t ix = input[token];
    if (ix < 0 || ix >= vocab_size) {
      continue;
    }
    uint4 *dst = output + token * vec_dim;
    const uint4 *src = weight + ix * vec_dim;
    for (int64_t j = threadIdx.x; j < vec_dim; j += blockDim.x) {
      dst[j] = src[j];
    }
  }
}

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *__restrict__ input,
                                       T *__restrict__ output,
                                       const T *__restrict__ weight,
                                       int64_t num_tokens, int64_t embed_dim,
                                       int64_t vocab_size) {
  for (int64_t token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const int64_t ix = input[token];
    if (ix < 0 || ix >= vocab_size) {
      continue;
    }
    T *dst = output + token * embed_dim;
    const T *src = weight + ix * embed_dim;
    for (int64_t j = threadIdx.x; j < embed_dim; j += blockDim.x) {
      dst[j] = src[j];
    }
  }
}

std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight->Dims().size(), 2);

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t num_tokens = static_cast<int64_t>(input->NumElements());
  const int64_t vocab_size = weight->Dims()[0];
  const int64_t embed_dim = weight->Dims()[1];
  auto output_dims = input->Dims();
  output_dims.push_back(embed_dim);

  auto dtype = weight->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  if (num_tokens == 0 || embed_dim == 0) {
    return output;
  }

  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(std::min<int64_t>(num_tokens, 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *in_ptr = static_cast<const int64_t *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        const bool aligned_vec4 =
            ((static_cast<size_t>(embed_dim) * sizeof(T)) % sizeof(uint4) ==
             0) &&
            ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0);
        if (aligned_vec4) {
          const int64_t vec_dim =
              (embed_dim * static_cast<int64_t>(sizeof(T))) /
              static_cast<int64_t>(sizeof(uint4));
          EmbeddingForwardVec4Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
              in_ptr, reinterpret_cast<uint4 *>(out_ptr),
              reinterpret_cast<const uint4 *>(w_ptr), num_tokens, vec_dim,
              vocab_size);
        } else {
          EmbeddingForwardKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
              in_ptr, out_ptr, w_ptr, num_tokens, embed_dim, vocab_size);
        }
      },
      "CUDA EmbeddingForward");

  return output;
}

template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *__restrict__ input_ptr,
                                        const T *__restrict__ grad_output_ptr,
                                        T *__restrict__ grad_weight_ptr,
                                        int64_t num_tokens,
                                        int64_t embedding_dim,
                                        int64_t vocab_size) {
  for (int64_t token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const int64_t token_id = input_ptr[token];
    if (token_id < 0 || token_id >= vocab_size) {
      continue;
    }
    const T *src = grad_output_ptr + token * embedding_dim;
    T *dst = grad_weight_ptr + token_id * embedding_dim;
    for (int64_t j = threadIdx.x; j < embedding_dim; j += blockDim.x) {
      atomicAdd(&dst[j], src[j]);
    }
  }
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight_dims.size(), 2);
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t vocab_size = weight_dims[0];
  const int64_t embedding_dim = weight_dims[1];
  CHECK_EQ(input->Dims().size() + 1, grad_output->Dims().size());
  for (size_t idx = 0; idx < input->Dims().size(); ++idx) {
    CHECK_EQ(input->Dims()[idx], grad_output->Dims()[idx]);
  }
  CHECK_EQ(*grad_output->Dims().rbegin(), embedding_dim);

  auto dtype = grad_output->Dtype();
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, dtype, grad_output->GetDevice());
  const int64_t num_tokens = static_cast<int64_t>(input->NumElements());

  if (grad_weight->NumElements() > 0) {
    grad_weight->Fill(0.0);
  }
  if (num_tokens == 0 || embedding_dim == 0) {
    return grad_weight;
  }

  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(std::min<int64_t>(num_tokens, 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingBackwardKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const int64_t *>(input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_weight->DataPtr()), num_tokens, embedding_dim,
            vocab_size);
      },
      "CUDA EmbeddingBackward");

  return grad_weight;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_EMBEDDING_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackward)

#undef REGISTER_CUDA_EMBEDDING_KERNEL
