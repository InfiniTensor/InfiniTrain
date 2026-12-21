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

// Stable sorting gives every repeated token a fixed accumulation order.
// Only the first row of each run writes to the gradient.
template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *ids, const int *order,
                                        const T *grad, T *weight, int count,
                                        int width, int vocab) {
  int row = blockIdx.x;
  auto id = ids[row];
  if (id < 0 || id >= vocab || (row && ids[row - 1] == id)) return;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float sum = 0;
    for (int i = row; i < count && ids[i] == id; ++i)
      sum += common::cuda::Cast<float>(
          grad[static_cast<size_t>(order[i]) * width + j]);
    weight[id * width + j] = common::cuda::Cast<T>(sum);
  }
}

__global__ void InitTokenOrder(int *order, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) order[i] = i;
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

  const int vocab_size = weight_dims[0];
  const int embedding_dim = weight_dims[1];
  CHECK_EQ(input->Dims().size() + 1, grad_output->Dims().size());
  for (int idx = 0; idx < input->Dims().size(); ++idx) {
    CHECK_EQ(input->Dims()[idx], grad_output->Dims()[idx]);
  }
  CHECK_EQ(*grad_output->Dims().rbegin(), embedding_dim);

  auto dtype = grad_output->Dtype();
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, dtype, grad_output->GetDevice());
  const int num_tokens = input->NumElements();
  grad_weight->Fill(0.0);
  if (!num_tokens) return grad_weight;
  auto ids = static_cast<const int64_t *>(input->DataPtr());
  int64_t *sorted;
  int *indices;
  CUDA_CHECK(
      cudaMallocAsync(&sorted, sizeof(int64_t) * num_tokens, cuda_stream));
  CUDA_CHECK(
      cudaMallocAsync(&indices, 2 * sizeof(int) * num_tokens, cuda_stream));
  InitTokenOrder<<<(num_tokens + 255) / 256, 256, 0, cuda_stream>>>(indices,
                                                                    num_tokens);
  void *scratch = nullptr;
  size_t bytes = 0;
  auto sort = [&]() {
    return cub::DeviceRadixSort::SortPairs(scratch, bytes, ids, sorted, indices,
                                           indices + num_tokens, num_tokens, 0,
                                           64, cuda_stream);
  };
  CUDA_CHECK(sort());
  CUDA_CHECK(cudaMallocAsync(&scratch, bytes, cuda_stream));
  CUDA_CHECK(sort());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingBackwardKernel<<<num_tokens, 256, 0, cuda_stream>>>(
            sorted, indices + num_tokens,
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_weight->DataPtr()), num_tokens, embedding_dim,
            vocab_size);
      },
      "CUDA EmbeddingBackward");
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(scratch, cuda_stream));
  CUDA_CHECK(cudaFreeAsync(indices, cuda_stream));
  CUDA_CHECK(cudaFreeAsync(sorted, cuda_stream));
  return grad_weight;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_EMBEDDING_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackward)

#undef REGISTER_CUDA_EMBEDDING_KERNEL
