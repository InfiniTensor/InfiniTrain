#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int64_t kMaxEmbeddingBlocks = 65535;
constexpr int kEmbeddingBlockThreads = 256;

}  // namespace

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *__restrict__ input,
                                       T *__restrict__ output,
                                       const T *__restrict__ weight,
                                       int64_t num_tokens, int64_t embed_dim,
                                       int64_t vocab_size) {
  const int64_t total = num_tokens * embed_dim;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t tok = idx / embed_dim;
    const int64_t col = idx % embed_dim;
    const int64_t ix = input[tok];
    if (ix < 0 || ix >= vocab_size) {
      continue;
    }
    output[idx] = weight[ix * embed_dim + col];
  }
}

std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight->Dims().size(), 2);

  const int64_t num_tokens = static_cast<int64_t>(input->NumElements());
  const int64_t vocab_size = weight->Dims()[0];
  const int64_t embed_dim = weight->Dims()[1];
  auto output_dims = input->Dims();
  output_dims.push_back(embed_dim);

  auto dtype = weight->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  if (num_tokens == 0 || embed_dim == 0 || vocab_size == 0) {
    return output;
  }

  auto input_contig = input->IsContiguous() ? input
                                            : input->EnsureContiguous(
                                                  "EmbeddingForward",
                                                  FallbackReason::kUnadaptedOp);
  auto weight_contig =
      weight->IsContiguous()
          ? weight
          : weight->EnsureContiguous("EmbeddingForward",
                                     FallbackReason::kUnadaptedOp);

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t total = num_tokens * embed_dim;
  const int num_blocks = static_cast<int>(std::min<int64_t>(
      (total + kEmbeddingBlockThreads - 1) / kEmbeddingBlockThreads,
      kMaxEmbeddingBlocks));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingForwardKernel<<<num_blocks, kEmbeddingBlockThreads, 0,
                                 cuda_stream>>>(
            static_cast<const int64_t *>(input_contig->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<const T *>(weight_contig->DataPtr()), num_tokens,
            embed_dim, vocab_size);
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
  const int64_t token_stride = static_cast<int64_t>(gridDim.x) * blockDim.y;
  for (int64_t tok =
           static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       tok < num_tokens; tok += token_stride) {
    const int64_t token_id = input_ptr[tok];
    if (token_id < 0 || token_id >= vocab_size) {
      continue;
    }
    const T *src_row = grad_output_ptr + tok * embedding_dim;
    T *dst_row = grad_weight_ptr + token_id * embedding_dim;
    for (int64_t j = threadIdx.x; j < embedding_dim; j += blockDim.x) {
      atomicAdd(&dst_row[j], src_row[j]);
    }
  }
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight_dims.size(), 2);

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
  if (vocab_size == 0 || embedding_dim == 0) {
    return grad_weight;
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t num_tokens = static_cast<int64_t>(input->NumElements());
  auto input_contig =
      (num_tokens == 0 || input->IsContiguous())
          ? input
          : input->EnsureContiguous("EmbeddingBackward",
                                    FallbackReason::kUnadaptedOp);
  auto grad_output_contig =
      (num_tokens == 0 || grad_output->IsContiguous())
          ? grad_output
          : grad_output->EnsureContiguous("EmbeddingBackward",
                                          FallbackReason::kUnadaptedOp);

  int tx = 32;
  while (tx < kEmbeddingBlockThreads && tx < embedding_dim) {
    tx <<= 1;
  }
  const int ty = kEmbeddingBlockThreads / tx;
  const dim3 block(tx, ty);
  const int num_blocks = static_cast<int>(
      std::min<int64_t>((num_tokens + ty - 1) / ty, kMaxEmbeddingBlocks));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        grad_weight->Fill(0.0);
        if (num_tokens == 0) {
          return;
        }
        EmbeddingBackwardKernel<<<num_blocks, block, 0, cuda_stream>>>(
            static_cast<const int64_t *>(input_contig->DataPtr()),
            static_cast<const T *>(grad_output_contig->DataPtr()),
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
