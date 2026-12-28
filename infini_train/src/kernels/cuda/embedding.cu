#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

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

namespace {
// Limit each block to 16 KiB of dynamic scratch and bound the index scan.
// Larger inputs retain the linear scatter path.
constexpr int kMaxOrderedTokens = 8192;
constexpr int kEmbeddingWarps = 8;

// Each warp builds a stable match list for a disjoint contiguous token range.
// Matching blocks own disjoint columns, each summed in token order.
__global__ void EmbeddingBackwardRowsKernel(const int64_t *__restrict__ ids,
                                            const float *__restrict__ dy,
                                            float *__restrict__ dw, int tokens,
                                            int64_t width, int64_t vocab) {
  const int token = blockIdx.x;
  const int64_t id = ids[token];
  if (id < 0 || id >= vocab) {
    return;
  }
  const int range_size =
      32 * ((tokens + kEmbeddingWarps * 32 - 1) / (kEmbeddingWarps * 32));
  extern __shared__ unsigned short rows[];
  __shared__ int counts[kEmbeddingWarps];
  __shared__ int local_rank;
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int start = warp * range_size, stop = min(start + range_size, tokens);
  int count = 0;
  for (int base = start; base < stop; base += 32) {
    const int row = base + lane;
    const unsigned mask =
        __ballot_sync(0xffffffffu, row < stop && ids[row] == id);
    if (mask & (1u << lane)) {
      const int pos = count + __popc(mask & ((1u << lane) - 1));
      rows[start + pos] = row;
      if (row == token) {
        local_rank = pos;
      }
    }
    count += __popc(mask);
  }
  if (!lane) {
    counts[warp] = count;
  }
  __syncthreads();
  // Combine the rank within this warp with all earlier counts. For m
  // matches, rank r owns column tiles r, r + m, ... in that output row.
  int rank = local_rank, total = 0;
#pragma unroll
  for (int i = 0; i < kEmbeddingWarps; ++i) {
    rank += i < token / range_size ? counts[i] : 0;
    total += counts[i];
  }
  const int span = total > 4 ? 64 : blockDim.x;
  if (threadIdx.x >= span) {
    return;
  }
  for (int64_t col = rank * span + threadIdx.x; col < width;
       col += total * span) {
    float sum = 0.f;
    for (int i = 0; i < kEmbeddingWarps; ++i) {
      const int start = i * range_size, stop = start + counts[i];
#pragma unroll 16
      for (int j = start; j < stop; ++j) {
        sum += dy[rows[j] * width + col];
      }
    }
    dw[id * width + col] = sum;
  }
}
}  // namespace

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

void EmbeddingBackwardOut(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &grad_output,
                          const std::shared_ptr<Tensor> &grad_weight) {
  const auto &weight_dims = grad_weight->Dims();
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight_dims.size(), 2);
  CHECK(grad_weight->Dtype() == grad_output->Dtype());
  CHECK(grad_weight->GetDevice() == grad_output->GetDevice());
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
  const int64_t num_tokens = static_cast<int64_t>(input->NumElements());

  if (grad_weight->NumElements() > 0) {
    CUDA_CHECK(cudaMemsetAsync(grad_weight->DataPtr(), 0,
                               grad_weight->SizeInBytes(), cuda_stream));
  }
  if (num_tokens == 0 || embedding_dim == 0 || vocab_size == 0) {
    return;
  }

  constexpr int kThreads = kEmbeddingWarps * 32;
  const int num_blocks = static_cast<int>(std::min<int64_t>(num_tokens, 65535));

  if (IsStridedViewMode() && num_tokens <= kMaxOrderedTokens &&
      dtype == DataType::kFLOAT32) {
    const auto slots = ((num_tokens + kThreads - 1) / kThreads) * kThreads;
    EmbeddingBackwardRowsKernel<<<
        num_blocks, kThreads, slots * sizeof(unsigned short), cuda_stream>>>(
        static_cast<const int64_t *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()),
        static_cast<int>(num_tokens), embedding_dim, vocab_size);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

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
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(weight_dims.size(), 2);
  auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(),
                                              grad_output->GetDevice());
  EmbeddingBackwardOut(input, grad_output, grad_weight);
  return grad_weight;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_EMBEDDING_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackwardOut)

#undef REGISTER_CUDA_EMBEDDING_KERNEL
