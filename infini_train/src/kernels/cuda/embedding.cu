#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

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
#include "infini_train/src/kernels/common/embedding_validation.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::cuda {
namespace {

struct DenseEmbedding {};

template <typename T, bool strided, typename Layout>
__global__ void EmbeddingForwardKernel(
    const int64_t *input, const T *weight, T *output, int64_t total,
    int64_t width, int64_t vocab, const INFINITRAIN_GRID_CONSTANT Layout ids,
    int64_t row_stride, int64_t col_stride) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    int64_t row = i / width;
    if constexpr (strided)
      row = CudaOffset(row, ids.ndim, ids.out_strides, ids.in_strides);
    const auto id = input[row];
    const auto col = i % width;
    output[i] = id < 0 || id >= vocab
                    ? T(0.f)
                    : weight[strided ? id * row_stride + col * col_stride
                                     : id * width + col];
  }
}

template <typename T, bool strided, typename Layout>
__global__ void EmbeddingBackwardKernel(
    const int64_t *input, const T *grad, T *weight, int64_t tokens,
    int64_t width, int64_t vocab, const INFINITRAIN_GRID_CONSTANT Layout rows,
    int64_t col_stride) {
  // Each group of lanes owns one token and accumulates adjacent columns.
  // Only its first lane reads the token ID and decodes the row coordinates.
  __shared__ int64_t ids[8], offsets[8];
  const auto group = threadIdx.y;
  for (int64_t base = blockIdx.x * blockDim.y; base < tokens;
       base += gridDim.x * blockDim.y) {
    const auto token = base + group;
    if (threadIdx.x == 0 && token < tokens) {
      int64_t pos = token;
      int64_t row = token * width;
      if constexpr (strided)
        CudaOffsets2(token, rows.ndim, rows.out_strides, rows.a_strides,
                     rows.b_strides, pos, row);
      ids[group] = input[pos];
      offsets[group] = row;
    }
    __syncthreads();
    if (token < tokens) {
      const auto id = ids[group];
      if (id >= 0 && id < vocab) {
        for (int64_t j = threadIdx.x; j < width; j += blockDim.x)
          atomicAdd(weight + id * width + j,
                    grad[offsets[group] + (strided ? j * col_stride : j)]);
      }
    }
    __syncthreads();
  }
}

__global__ void PrepareEmbeddingPairs(
    const int64_t *input, uint64_t *keys, int *indices, int tokens,
    int64_t vocab, const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout ids) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens) return;
  const auto id =
      input[CudaOffset(i, ids.ndim, ids.out_strides, ids.in_strides)];
  keys[i] = static_cast<uint64_t>(id < 0 || id >= vocab ? vocab : id);
  indices[i] = i;
}

template <typename T>
__global__ void AccumulateEmbeddingRuns(
    const uint64_t *keys, const int *indices, const T *grad, T *weight,
    int tokens, uint64_t vocab, int64_t width, int64_t col_stride,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout rows) {
  const int pos = blockIdx.x;
  const auto id = keys[pos];
  if (id >= vocab || (pos && keys[pos - 1] == id)) return;
  // The stable sort leaves equal IDs in token order. Only the first block
  // in each run writes this row, rounding the contribution once before add.
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
    Acc sum = 0;
    for (int i = pos; i < tokens && keys[i] == id; ++i) {
      const auto row = rows.ndim == 1
                           ? indices[i] * rows.in_strides[0]
                           : CudaOffset(indices[i], rows.ndim, rows.out_strides,
                                        rows.in_strides);
      sum += common::cuda::Cast<Acc>(grad[row + j * col_stride]);
    }
    auto &value = weight[id * width + j];
    const T contribution = common::cuda::Cast<T>(sum);
    value = common::cuda::Cast<T>(common::cuda::Cast<Acc>(value) +
                                  common::cuda::Cast<Acc>(contribution));
  }
}

cudaStream_t EmbeddingStream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

}  // namespace

std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK(input->GetDevice() == weight->GetDevice());
  CHECK(!input->Dims().empty());
  CHECK_EQ(weight->Dims().size(), 2);
  const auto vocab = weight->Dims()[0];
  const auto width = weight->Dims()[1];
  auto shape = input->Dims();
  shape.push_back(width);
  auto output =
      std::make_shared<Tensor>(shape, weight->Dtype(), weight->GetDevice());
  const int64_t total = output->NumElements();
  if (!total) return output;
  if (!vocab) {
    output->Fill(0.f);
    return output;
  }
  constexpr int kThreads = 256;
  const int blocks = std::min<int64_t>(1 + (total - 1) / kThreads, 65535);
  const auto stream = EmbeddingStream(input->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      weight->Dtype(),
      [&]<typename T>() {
        auto launch = [&]<bool strided>(const auto &ids) {
          EmbeddingForwardKernel<T, strided><<<blocks, kThreads, 0, stream>>>(
              static_cast<const int64_t *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<T *>(output->DataPtr()), total, width, vocab, ids,
              weight->Strides()[0], weight->Strides()[1]);
          CUDA_CHECK(cudaGetLastError());
        };
        if (input->IsContiguous() && weight->IsContiguous())
          launch.template operator()<false>(DenseEmbedding{});
        else
          launch.template operator()<true>(
              MakeCudaUnaryLayout(input->Dims(), input->Strides()));
      },
      "CUDA EmbeddingForward");
  return output;
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->GetDevice() == grad_output->GetDevice());
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK(!input->Dims().empty());
  CHECK_EQ(weight_dims.size(), 2);
  const auto width = weight_dims[1];
  auto shape = input->Dims();
  shape.push_back(width);
  CHECK(grad_output->Dims() == shape);

  auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(),
                                              grad_output->GetDevice());
  if (!grad_weight->NumElements()) return grad_weight;
  grad_weight->Fill(0.f);
  const int64_t tokens = input->NumElements();
  if (!tokens) return grad_weight;
  const int threads_x = width >= 256 ? 256 : 32;
  const int groups = 256 / threads_x;
  const dim3 threads(threads_x, groups);
  const int blocks = std::min<int64_t>(1 + (tokens - 1) / groups, 65535);
  const auto stream = EmbeddingStream(input->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        auto launch = [&]<bool strided>(const auto &rows) {
          EmbeddingBackwardKernel<T, strided><<<blocks, threads, 0, stream>>>(
              static_cast<const int64_t *>(input->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_weight->DataPtr()), tokens, width,
              weight_dims[0], rows, grad_output->Strides().back());
          CUDA_CHECK(cudaGetLastError());
        };
        if (input->IsContiguous() && grad_output->IsContiguous()) {
          launch.template operator()<false>(DenseEmbedding{});
        } else {
          auto outer =
              std::span(grad_output->Strides()).first(input->Dims().size());
          launch.template operator()<true>(
              MakeCudaBinaryLayout(input->Dims(), input->Strides(), outer));
        }
      },
      "CUDA EmbeddingBackward");
  return grad_weight;
}

void EmbeddingBackwardAccumulate(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &grad_output,
                                 const std::shared_ptr<Tensor> &grad_weight) {
  detail::ValidateEmbeddingAccumulation(input, grad_output, grad_weight);
  if (!grad_weight->NumElements() || !input->NumElements()) return;
  const int tokens = CheckedInt32Size(input->NumElements(), "Embedding tokens");
  const auto vocab = grad_weight->Dims()[0];
  const auto width = grad_weight->Dims()[1];
  const auto device = input->GetDevice();
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto *runtime_stream = runtime->GetStream(device);
  const auto stream =
      static_cast<core::cuda::CudaStream *>(runtime_stream)->cuda_stream();
  const auto allocate = [=](size_t bytes) {
    void *ptr;
    runtime->MallocAsync(&ptr, bytes, runtime_stream);
    auto release = [=](void *p) { runtime->FreeAsync(p, runtime_stream); };
    return std::unique_ptr<void, decltype(release)>(ptr, release);
  };
  auto pairs = allocate(2 * (sizeof(uint64_t) + sizeof(int)) * tokens);
  auto *keys = static_cast<uint64_t *>(pairs.get());
  auto *sorted_keys = keys + tokens;
  auto *indices = reinterpret_cast<int *>(sorted_keys + tokens);
  auto *sorted_indices = indices + tokens;
  constexpr int kThreads = 256;
  const auto blocks = CheckedGridBlocks(tokens, kThreads, "Embedding pairs");
  PrepareEmbeddingPairs<<<blocks, kThreads, 0, stream>>>(
      static_cast<const int64_t *>(input->DataPtr()), keys, indices, tokens,
      vocab, MakeCudaUnaryLayout(input->Dims(), input->Strides()));
  CUDA_CHECK(cudaGetLastError());

  const int bits = std::bit_width(static_cast<uint64_t>(vocab));
  size_t bytes = 0;
  auto sort = [&](void *workspace) {
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        workspace, bytes, keys, sorted_keys, indices, sorted_indices, tokens, 0,
        bits, stream));
  };
  sort(nullptr);
  auto workspace = allocate(bytes);
  sort(workspace.get());

  const auto rows = MakeCudaUnaryLayout(
      input->Dims(),
      std::span(grad_output->Strides()).first(input->Dims().size()));
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        AccumulateEmbeddingRuns<<<tokens, kThreads, 0, stream>>>(
            sorted_keys, sorted_indices,
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_weight->DataPtr()), tokens, vocab, width,
            grad_output->Strides().back(), rows);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA EmbeddingBackwardAccumulate");
  TensorAccess::BumpVersion(*grad_weight);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_EMBEDDING_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, true, false)

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingBackward)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, EmbeddingBackwardAccumulate,
    infini_train::kernels::cuda::EmbeddingBackwardAccumulate, true, false,
    infini_train::MutatedArgs<2>(), infini_train::ContiguousArgs<2>())

#undef REGISTER_CUDA_EMBEDDING_KERNEL
