#include <algorithm>
#include <cstdint>
#include <memory>

#include <cub/block/block_scan.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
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

template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *input_ptr,
                                        const T *grad_output_ptr,
                                        T *grad_weight_ptr, int num_tokens,
                                        int embedding_dim, int vocab_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_tokens) {
    return;
  }

  int token_id = static_cast<int>(input_ptr[idx]);
  if (token_id < 0 || token_id >= vocab_size) {
    return;
  }

  for (int j = 0; j < embedding_dim; ++j) {
    atomicAdd(&grad_weight_ptr[token_id * embedding_dim + j],
              grad_output_ptr[idx * embedding_dim + j]);
  }
}

// Groups of 32 candidate positions produce one ballot each. Compact their
// set bits in input order so even a highly repeated token has an ordered
// sum with independent loads. Only the first occurrence writes the row.
// With an index, store the row at the owner's token position instead.
constexpr int kSparseTokens = 8192;
__global__ void EmbeddingSparseBackward(const int64_t *ids, const float *dy,
                                        float *dw, int tokens, int64_t width,
                                        int64_t vocab, int32_t *index) {
  const int pos = blockIdx.x;
  const int64_t row = ids[pos];
  if (row < 0 || row >= vocab) return;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ Scan::TempStorage storage;
  __shared__ unsigned matches[kSparseTokens / 32];
  __shared__ unsigned short offsets[kSparseTokens];
  bool earlier = false;
  const int tid = threadIdx.x;
  for (int start = 0; start < tokens; start += blockDim.x) {
    const int i = start + tid;
    const bool hit = i < tokens && ids[i] == row;
    earlier |= hit && i < pos;
    const unsigned mask = __ballot_sync(0xffffffffu, hit);
    if (tid % 32 == 0) matches[i / 32] = mask;
  }
  if (__syncthreads_or(earlier)) return;
  unsigned bits = tid * 32 < tokens ? matches[tid] : 0;
  int cursor, count;
  Scan(storage).ExclusiveSum(__popc(bits), cursor, count);
  while (bits) {
    offsets[cursor++] = tid * 32 + __ffs(bits) - 1;
    bits &= bits - 1;
  }
  __syncthreads();
  if (index && tid == 0) index[row] = pos;
  auto *dst = dw + (index ? pos : row) * width;
  for (int64_t col = tid; col < width; col += blockDim.x) {
    float sum = 0.0f;
    int i = 0;
    for (; i + 7 < count; i += 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) sum += dy[offsets[i + k] * width + col];
    }
    for (; i < count; ++i) sum += dy[offsets[i] * width + col];
    dst[col] = sum;
  }
}

// Longer batches do not fit in one bitmap. Each warp owns a vocabulary
// row and uses the first match as its destination in the compact buffer.
__global__ void EmbeddingLongIndexed(const int64_t *ids, const float *dy,
                                     float *values, int64_t tokens,
                                     int64_t width, int64_t vocab,
                                     int32_t *index) {
  const int lane = threadIdx.x % 32;
  for (int64_t row = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
       row < vocab; row += int64_t(gridDim.x) * blockDim.x / 32) {
    int32_t owner = -1;
    for (int64_t start = 0; start < tokens; start += 32) {
      const auto i = start + lane;
      unsigned mask = __ballot_sync(0xffffffffu, i < tokens && ids[i] == row);
      while (mask) {
        const int64_t pos = start + __ffs(mask) - 1;
        const bool first = owner < 0;
        if (first) owner = static_cast<int32_t>(pos);
        for (int64_t col = lane; col < width; col += 32) {
          auto &v = values[owner * width + col];
          v = (first ? 0.0f : v) + dy[pos * width + col];
        }
        mask &= mask - 1;
      }
    }
    if (lane == 0) index[row] = owner;
  }
}

IndexedRows EmbeddingIndexedRows(const std::shared_ptr<Tensor> &input,
                                 const std::vector<int64_t> &dims,
                                 const std::shared_ptr<Tensor> &grad) {
  CHECK_EQ(dims.size(), 2);
  CHECK(input->Dtype() == DataType::kINT64 &&
        grad->Dtype() == DataType::kFLOAT32);
  CHECK(input->GetDevice() == grad->GetDevice());
  const auto dev = input->GetDevice();
  const int64_t n = input->NumElements(), rows = dims[0], width = dims[1];
  CHECK_GT(n, 0);
  CHECK_LE(n, INT32_MAX);
  CHECK_GT(width, 0);
  CHECK_GT(rows, 0);
  CHECK_EQ(grad->NumElements(), size_t(n) * width);
  const auto ids = input->Contiguous();
  const auto dy = grad->Contiguous();
  auto idx = std::make_shared<Tensor>(std::vector<int64_t>{rows},
                                      DataType::kINT32, dev);
  auto values = std::make_shared<Tensor>(std::vector<int64_t>{n, width},
                                         DataType::kFLOAT32, dev);
  auto *map = static_cast<int32_t *>(idx->DataPtr());
  const auto *x = static_cast<const int64_t *>(ids->DataPtr());
  const auto *p = static_cast<const float *>(dy->DataPtr());
  auto *v = static_cast<float *>(values->DataPtr());
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  if (n <= kSparseTokens) {
    CUDA_CHECK(cudaMemsetAsync(map, 0xff, idx->SizeInBytes(), stream));
    EmbeddingSparseBackward<<<n, 256, 0, stream>>>(x, p, v, n, width, rows,
                                                   map);
  } else {
    const int blocks = std::min<int64_t>((rows + 7) / 8, 65535);
    EmbeddingLongIndexed<<<blocks, 256, 0, stream>>>(x, p, v, n, width, rows,
                                                     map);
  }
  CUDA_CHECK(cudaGetLastError());
  return {idx, values};
}

__global__ void MaterializeRowsKernel(const int32_t *map, const float *values,
                                      float *dst, int64_t rows, int64_t width,
                                      int64_t count) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto src = map[row];
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x)
      dst[row * width + col] =
          src >= 0 && src < count ? values[src * width + col] : 0.0f;
  }
}
std::shared_ptr<Tensor> MaterializeIndexedRows(
    const std::shared_ptr<Tensor> &index,
    const std::shared_ptr<Tensor> &values) {
  const auto dev = index->GetDevice();
  const auto rows = index->Dims()[0], width = values->Dims()[1];
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{rows, width},
                                      DataType::kFLOAT32, dev);
  if (!out->NumElements()) return out;
  const auto map = index->Contiguous(), data = values->Contiguous();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  MaterializeRowsKernel<<<std::min<int64_t>(rows, 65535), 256, 0, stream>>>(
      static_cast<const int32_t *>(map->DataPtr()),
      static_cast<const float *>(data->DataPtr()),
      static_cast<float *>(out->DataPtr()), rows, width, values->Dims()[0]);
  CUDA_CHECK(cudaGetLastError());
  return out;
}

// Keep one row in registers when it fits. All lanes participate in each
// ballot, even for partial rows. Each component sees tokens in input order.
template <int Items>
__global__ void EmbeddingRegisterBackward(const int64_t *__restrict__ ids,
                                          const float *__restrict__ dy,
                                          float *__restrict__ dw,
                                          int64_t tokens, int width,
                                          int vocab) {
  const int lane = threadIdx.x % 32;
  const int64_t row = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (row >= vocab) return;
  float sums[Items] = {};
  for (int64_t start = 0; start < tokens; start += 32) {
    const int64_t i = start + lane;
    unsigned hits = __ballot_sync(0xffffffffu, i < tokens && ids[i] == row);
    while (hits) {
      const auto *src = dy + (start + __ffs(hits) - 1) * width;
#pragma unroll
      for (int j = 0; j < Items; ++j) {
        const int col = lane + 32 * j;
        if (col < width) sums[j] += src[col];
      }
      hits &= hits - 1;
    }
  }
  auto *dst = dw + row * width;
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int col = lane + 32 * j;
    if (col < width) dst[col] = sums[j];
  }
}

// Each warp owns a row. Ballots enumerate its input positions in increasing
// order, including duplicates. Unreferenced rows are zeroed in the same launch.
__global__ void EmbeddingRowsBackward(const int64_t *ids, const float *dy,
                                      float *dw, int64_t tokens, int64_t width,
                                      int64_t vocab) {
  const int lane = threadIdx.x % 32;
  const int64_t row = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (row >= vocab) return;
  auto *dst = dw + row * width;
  bool seen = false;
  for (int64_t start = 0; start < tokens; start += 32) {
    const int64_t i = start + lane;
    unsigned matches = __ballot_sync(0xffffffffu, i < tokens && ids[i] == row);
    while (matches) {
      const auto *src = dy + (start + __ffs(matches) - 1) * width;
      for (int64_t c = lane; c < width; c += 32)
        dst[c] = (seen ? dst[c] : 0.0f) + src[c];
      seen = true;
      matches &= matches - 1;
    }
  }
  if (!seen)
    for (int64_t c = lane; c < width; c += 32) dst[c] = 0.0f;
}

// Long sequences with narrow vectors would rescan every ID for every row.
// Share each scan over a group of rows. The same lane owns a given output
// component throughout, so even repeated IDs need no atomics or barriers.
template <int RowsPerWarp>
__global__ void EmbeddingGroupedBackward(const int64_t *ids, const float *dy,
                                         float *dw, int64_t tokens,
                                         int64_t width, int64_t vocab) {
  const int lane = threadIdx.x % 32;
  const int64_t warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int64_t first = warp * RowsPerWarp;
  if (first >= vocab) return;
  const int64_t last =
      first + RowsPerWarp < vocab ? first + RowsPerWarp : vocab;
  for (int64_t row = first; row < last; ++row)
    for (int64_t col = lane; col < width; col += 32)
      dw[row * width + col] = 0.0f;

  for (int64_t start = 0; start < tokens; start += 32) {
    const int64_t i = start + lane;
    const int64_t row = i < tokens ? ids[i] : -1;
    unsigned mask = __ballot_sync(0xffffffffu, row >= first && row < last);
    while (mask) {
      const int pos = __ffs(mask) - 1;
      const int target = __shfl_sync(0xffffffffu, static_cast<int>(row), pos);
      for (int64_t col = lane; col < width; col += 32)
        dw[int64_t(target) * width + col] += dy[(start + pos) * width + col];
      mask &= mask - 1;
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
  // Avoid unordered updates even when an individual row scan would be
  // expensive. Group the scans once their ballot count exceeds the width.
  if (dtype == DataType::kFLOAT32 && vocab_size > 0 && embedding_dim > 0 &&
      input->IsContiguous() && grad_output->IsContiguous()) {
    constexpr int warps = 8;
    const auto *ids = static_cast<const int64_t *>(input->DataPtr());
    const auto *dy = static_cast<const float *>(grad_output->DataPtr());
    auto *dw = static_cast<float *>(grad_weight->DataPtr());
    const auto tokens = input->NumElements();
    // The bitmap is bounded and needs no global workspace. Keep the original
    // grouped or row-owned paths for dense tables and longer sequences.
    if (tokens > 0 && tokens <= kSparseTokens && size_t(vocab_size) >= tokens &&
        embedding_dim >= 32) {
      CUDA_CHECK(
          cudaMemsetAsync(dw, 0, grad_weight->SizeInBytes(), cuda_stream));
      EmbeddingSparseBackward<<<tokens, 256, 0, cuda_stream>>>(
          ids, dy, dw, static_cast<int>(tokens), embedding_dim, vocab_size,
          nullptr);
    } else if (tokens <= size_t(embedding_dim) * 32) {
      const int blocks = 1 + (vocab_size - 1) / warps;
      constexpr int items = 32;
      if (embedding_dim <= items * 32) {
        EmbeddingRegisterBackward<items>
            <<<blocks, warps * 32, 0, cuda_stream>>>(ids, dy, dw, tokens,
                                                     embedding_dim, vocab_size);
      } else {
        EmbeddingRowsBackward<<<blocks, warps * 32, 0, cuda_stream>>>(
            ids, dy, dw, tokens, embedding_dim, vocab_size);
      }
    } else {
      constexpr int rows_per_warp = 32;
      const int blocks = 1 + (vocab_size - 1) / (warps * rows_per_warp);
      EmbeddingGroupedBackward<rows_per_warp>
          <<<blocks, warps * 32, 0, cuda_stream>>>(ids, dy, dw, tokens,
                                                   embedding_dim, vocab_size);
    }
    CUDA_CHECK(cudaGetLastError());
    return grad_weight;
  }

  const int num_tokens = input->NumElements();
  const int threads_per_block = 256;
  const int num_blocks =
      (num_tokens + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        grad_weight->Fill(0.0);
        EmbeddingBackwardKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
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

REGISTER_CUDA_EMBEDDING_KERNEL(EmbeddingIndexedRows)
REGISTER_CUDA_EMBEDDING_KERNEL(MaterializeIndexedRows)

#undef REGISTER_CUDA_EMBEDDING_KERNEL
