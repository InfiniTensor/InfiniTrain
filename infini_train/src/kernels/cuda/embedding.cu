#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include <cub/device/device_radix_sort.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *input, T *output,
                                       const T *weight, int batch_size,
                                       int max_seqlen, int embed_dim,
                                       int vocab_size) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= batch_size * max_seqlen * embed_dim) {
    return;
  }

  int bt = idx / embed_dim;
  int b = bt / max_seqlen;
  int t = bt % max_seqlen;
  int c = idx % embed_dim;

  int ix = static_cast<int>(input[b * max_seqlen + t]);
  if (ix < 0 || ix >= vocab_size) {
    return;
  }
  output[b * max_seqlen * embed_dim + t * embed_dim + c] =
      weight[ix * embed_dim + c];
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

  const int batch_size = input->Dims().size() == 2 ? input->Dims()[0] : 1;
  const int max_seqlen =
      input->Dims().size() == 2 ? input->Dims()[1] : input->Dims()[0];
  const int vocab_size = weight->Dims()[0];
  const int embed_dim = weight->Dims()[1];
  auto output_dims = input->Dims();
  output_dims.push_back(embed_dim);

  auto dtype = weight->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  int threads_per_block = 256;
  int num_blocks =
      (batch_size * max_seqlen * embed_dim + threads_per_block - 1) /
      threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingForwardKernel<<<num_blocks, threads_per_block, 0,
                                 cuda_stream>>>(
            static_cast<const int64_t *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<const T *>(weight->DataPtr()), batch_size, max_seqlen,
            embed_dim, vocab_size);
      },
      "CUDA EmbeddingForward");

  return output;
}

namespace {
__global__ void InitPositions(int *positions, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) positions[i] = i;
}

// Stable sorting keeps equal IDs in input order. Only the first position of
// each run writes its row, so repeated IDs never race or round on each update.
template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *ids,
                                        const int *positions, const T *dy,
                                        T *dw, int count, int64_t width,
                                        int64_t vocab_size) {
  const int first = blockIdx.x;
  const int64_t id = ids[first];
  if (id < 0 || id >= vocab_size || (first && ids[first - 1] == id)) {
    return;
  }
  for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
    double sum = 0;
    for (int i = first; i < count && ids[i] == id; ++i) {
      sum += common::cuda::Cast<double>(dy[positions[i] * width + col]);
    }
    dw[id * width + col] = common::cuda::Cast<T>(sum);
  }
}
}  // namespace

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
  for (int idx = 0; idx < input->Dims().size(); ++idx) {
    CHECK_EQ(input->Dims()[idx], grad_output->Dims()[idx]);
  }
  CHECK_EQ(*grad_output->Dims().rbegin(), embedding_dim);

  auto dtype = grad_output->Dtype();
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, dtype, grad_output->GetDevice());
  if (grad_weight->NumElements() == 0) return grad_weight;
  CUDA_CHECK(cudaMemsetAsync(grad_weight->DataPtr(), 0,
                             grad_weight->SizeInBytes(), cuda_stream));
  if (input->NumElements() == 0) return grad_weight;

  CHECK_LE(input->NumElements(), std::numeric_limits<int>::max());
  const int num_tokens = input->NumElements();
  constexpr int kThreads = 256;
  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  TensorBuffer keys(device, num_tokens * sizeof(int64_t));
  TensorBuffer indices(device, 2 * sizeof(int) * num_tokens);
  auto *sorted_ids = static_cast<int64_t *>(keys.DataPtr());
  auto *positions = static_cast<int *>(indices.DataPtr());
  auto *sorted_positions = positions + num_tokens;
  InitPositions<<<1 + (num_tokens - 1) / kThreads, kThreads, 0, cuda_stream>>>(
      positions, num_tokens);
  CUDA_CHECK(cudaGetLastError());

  size_t bytes = 0;
  auto sort = [&](void *scratch) {
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        scratch, bytes, ids, sorted_ids, positions, sorted_positions,
        num_tokens, 0, 8 * sizeof(int64_t), cuda_stream));
  };
  sort(nullptr);
  TensorBuffer scratch(device, bytes);
  sort(scratch.DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingBackwardKernel<<<num_tokens, kThreads, 0, cuda_stream>>>(
            sorted_ids, sorted_positions,
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_weight->DataPtr()), num_tokens, embedding_dim,
            vocab_size);
        CUDA_CHECK(cudaGetLastError());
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
