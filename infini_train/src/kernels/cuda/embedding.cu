#include <algorithm>
#include <memory>
#include <type_traits>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *input, T *output,
                                       const T *weight, size_t num_tokens,
                                       int64_t embed_dim, int64_t vocab_size,
                                       StrideLayout ids, int64_t row_stride,
                                       int64_t col_stride) {
  for (size_t i = blockIdx.x; i < num_tokens; i += gridDim.x) {
    const auto id = input[ids.Offset(i)];
    if (id < 0 || id >= vocab_size) {
      for (int64_t j = threadIdx.x; j < embed_dim; j += blockDim.x)
        output[i * embed_dim + j] = T(0.0f);
      continue;
    }
    for (int64_t j = threadIdx.x; j < embed_dim; j += blockDim.x)
      output[i * embed_dim + j] = weight[id * row_stride + j * col_stride];
  }
}

std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK_EQ(weight->Dims().size(), 2);

  auto device = input->GetDevice();
  CHECK(device.IsCUDA() && device == weight->GetDevice());
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const auto vocab_size = weight->Dims()[0];
  const auto embed_dim = weight->Dims()[1];
  auto output_dims = input->Dims();
  output_dims.push_back(embed_dim);

  auto dtype = weight->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  if (!output->NumElements()) return output;
  const int num_blocks = std::min<size_t>(input->NumElements(), 65535);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        EmbeddingForwardKernel<<<num_blocks, 256, 0, cuda_stream>>>(
            static_cast<const int64_t *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<const T *>(weight->DataPtr()), input->NumElements(),
            embed_dim, vocab_size, LayoutOf(input), weight->Strides()[0],
            weight->Strides()[1]);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA EmbeddingForward");

  return output;
}

template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *input_ptr,
                                        const T *grad_output_ptr,
                                        T *grad_weight_ptr, size_t num_tokens,
                                        int64_t embedding_dim,
                                        int64_t vocab_size, StrideLayout ids,
                                        StrideLayout grad) {
  for (size_t i = blockIdx.x; i < num_tokens; i += gridDim.x) {
    const auto id = input_ptr[ids.Offset(i)];
    if (id < 0 || id >= vocab_size) continue;
    for (int64_t j = threadIdx.x; j < embedding_dim; j += blockDim.x)
      atomicAdd(&grad_weight_ptr[id * embedding_dim + j],
                grad_output_ptr[grad.Offset(i * embedding_dim + j)]);
  }
}

template <typename T, bool grouped>
__global__ void BroadcastEmbeddingBackwardKernel(
    const int64_t *ids, const T *grad, T *target, size_t repeats, int64_t width,
    int64_t vocab_size, StrideLayout layout, int64_t group_stride, bool outer) {
  const int row = grouped ? blockIdx.y : 0;
  const auto id = ids[row * group_stride];
  if (id < 0 || id >= vocab_size) return;
  unsigned matches = 1;
  if constexpr (grouped) {
    // Each valid ID is written only by its first row, even when IDs collide.
    for (int g = 0; g < row; ++g)
      if (ids[g * group_stride] == id) return;
    matches = 1u << row;
    for (int g = row + 1; g < gridDim.y; ++g)
      if (ids[g * group_stride] == id) matches |= 1u << g;
  }
  using Acc = std::conditional_t<grouped, double, float>;
  using Reduce = cub::BlockReduce<Acc, 256>;
  __shared__ typename Reduce::TempStorage storage;
  for (int64_t col = blockIdx.x; col < width; col += gridDim.x) {
    Acc sum = 0;
    for (size_t i = threadIdx.x; i < repeats; i += blockDim.x) {
      for (unsigned mask = matches; mask; mask &= mask - 1) {
        size_t token = i;
        if constexpr (grouped) {
          const int g = __ffs(mask) - 1;
          token = outer ? i * gridDim.y + g : g * repeats + i;
        }
        sum +=
            common::cuda::Cast<Acc>(grad[layout.Offset(token * width + col)]);
      }
    }
    const Acc total = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) {
      auto &dst = target[id * width + col];
      dst = common::cuda::Cast<T>(common::cuda::Cast<Acc>(dst) + total);
    }
    __syncthreads();
  }
}

void EmbeddingBackwardInto(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &grad_output,
                           const std::shared_ptr<Tensor> &grad_weight,
                           bool overwrite) {
  CHECK(input->Dtype() == DataType::kINT64);
  const auto &weight_dims = grad_weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  auto device = input->GetDevice();
  CHECK(device.IsCUDA() && device == grad_output->GetDevice());
  CHECK(device == grad_weight->GetDevice());
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const auto vocab_size = weight_dims[0];
  const auto embedding_dim = weight_dims[1];
  CHECK_EQ(input->Dims().size() + 1, grad_output->Dims().size());
  for (int idx = 0; idx < input->Dims().size(); ++idx) {
    CHECK_EQ(input->Dims()[idx], grad_output->Dims()[idx]);
  }
  CHECK_EQ(*grad_output->Dims().rbegin(), embedding_dim);
  CHECK(grad_weight->Dtype() == grad_output->Dtype());
  CHECK(grad_weight->IsContiguous()) << __func__;

  auto dtype = grad_output->Dtype();
  const auto num_tokens = input->NumElements();
  const int num_blocks = std::min<size_t>(num_tokens, 65535);
  // The dispatcher handles high-rank views only for non-void kernels.
  auto prepare = [&](const std::shared_ptr<Tensor> &source) {
    if (stride::FirstNonContiguous(source, 9))
      return stride::MaterializeInKernel("EmbeddingBackwardInto", source,
                                         "rank exceeds 8");
    return stride::PrepareCopySource(source, grad_weight);
  };
  const auto ids = prepare(input);
  const auto grad = prepare(grad_output);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (overwrite) {
          grad_weight->Fill(0.0);
        }
        if (!num_tokens || !embedding_dim) return;
        const auto indices = LayoutOf(ids);
        const auto *input_ptr = static_cast<const int64_t *>(ids->DataPtr());
        const auto *grad_ptr = static_cast<const T *>(grad->DataPtr());
        auto *target = static_cast<T *>(grad_weight->DataPtr());
        const bool outer = indices.strides[0] == 0;
        const int group_axis = outer ? 1 : 0;
        const int repeat_axis = 1 - group_axis;
        const auto groups = indices.sizes[group_axis];
        const auto repeats = indices.sizes[repeat_axis];
        const auto group_stride = indices.strides[group_axis];
        const int columns = std::min<int64_t>(embedding_dim, 65535);
        // Only a few long broadcast groups amortize the duplicate ID scan.
        if (sizeof(T) < sizeof(float) && indices.rank == 1 && outer) {
          BroadcastEmbeddingBackwardKernel<T, false>
              <<<columns, 256, 0, cuda_stream>>>(
                  input_ptr, grad_ptr, target, num_tokens, embedding_dim,
                  vocab_size, LayoutOf(grad), 0, false);
        } else if (sizeof(T) < sizeof(float) && indices.rank == 2 &&
                   ids->Dims().size() == 2 &&
                   indices.strides[repeat_axis] == 0 && group_stride > 0 &&
                   groups <= 8 && repeats >= 512) {
          BroadcastEmbeddingBackwardKernel<T, true>
              <<<dim3(columns, groups), 256, 0, cuda_stream>>>(
                  input_ptr, grad_ptr, target, repeats, embedding_dim,
                  vocab_size, LayoutOf(grad), group_stride, outer);
        } else {
          EmbeddingBackwardKernel<<<num_blocks, 256, 0, cuda_stream>>>(
              input_ptr, grad_ptr, target, num_tokens, embedding_dim,
              vocab_size, indices, LayoutOf(grad));
        }
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA EmbeddingBackwardInto");
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(),
                                              grad_output->GetDevice());
  EmbeddingBackwardInto(input, grad_output, grad_weight, /*overwrite=*/true);
  return grad_weight;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_EMBEDDING_KERNEL(kernel_name)                           \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackwardInto)

#undef REGISTER_CUDA_EMBEDDING_KERNEL
