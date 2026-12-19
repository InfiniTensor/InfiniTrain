#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxLayerNormOuterDims = 8;
constexpr int64_t kMaxLayerNormGrid = 65535;
constexpr int kLnTileX = 32;
constexpr int kLnTileY = 8;
constexpr int kLnStage2TileX = 16;
constexpr int kLnStage2TileY = 16;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

template <typename T>
inline bool IsStrideAligned16(int64_t stride) {
  return stride >= 0 &&
         ((static_cast<uint64_t>(stride) * sizeof(T)) % 16ULL) == 0ULL;
}

struct OuterStrideMeta {
  int ndim = 0;
  int64_t dims[kMaxLayerNormOuterDims] = {};
  int64_t strides[kMaxLayerNormOuterDims] = {};
};

__device__ inline int64_t ComputeOuterOffset(int64_t token_idx,
                                             const OuterStrideMeta &meta) {
  int64_t offset = 0;
  int64_t rem = token_idx;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.dims[d];
    rem /= meta.dims[d];
    offset += coord * meta.strides[d];
  }
  return offset;
}

OuterStrideMeta BuildOuterMeta(const std::vector<int64_t> &dims,
                               const std::vector<int64_t> &strides) {
  OuterStrideMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = dims[i];
    meta.strides[i] = strides[i];
  }
  return meta;
}

}  // namespace

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardContigKernel(const T *__restrict__ input,
                                             const T *__restrict__ weight,
                                             const T *__restrict__ bias,
                                             float *__restrict__ mean_out,
                                             float *__restrict__ rstd_out,
                                             T *__restrict__ output, float eps,
                                             int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int64_t token_idx = blockIdx.x;
  const T *x = input + token_idx * embed_dim;
  T *y = output + token_idx * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(x[i]);
    sum += val;
    sqsum += val * val;
  }

  float total_sum = BlockReduce(temp_storage_mean).Sum(sum);
  float total_sqsum = BlockReduce(temp_storage_rstd).Sum(sqsum);

  if (threadIdx.x == 0) {
    float mean = total_sum / embed_dim;
    float var = total_sqsum / embed_dim - mean * mean;
    float rstd = rsqrtf(var + eps);
    shared_mean = mean;
    shared_rstd = rstd;
    if (mean_out) {
      mean_out[token_idx] = mean;
    }
    if (rstd_out) {
      rstd_out[token_idx] = rstd;
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float norm = (common::cuda::Cast<float>(x[i]) - shared_mean) * shared_rstd;
    y[i] = common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[i]) +
                                 common::cuda::Cast<float>(bias[i]));
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int embed_dim,
                                       OuterStrideMeta in_outer) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int64_t token_idx = blockIdx.x;
  const T *x = input + ComputeOuterOffset(token_idx, in_outer);
  T *y = output + token_idx * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(x[i]);
    sum += val;
    sqsum += val * val;
  }

  float total_sum = BlockReduce(temp_storage_mean).Sum(sum);
  float total_sqsum = BlockReduce(temp_storage_rstd).Sum(sqsum);

  if (threadIdx.x == 0) {
    float mean = total_sum / embed_dim;
    float var = total_sqsum / embed_dim - mean * mean;
    float rstd = rsqrtf(var + eps);
    shared_mean = mean;
    shared_rstd = rstd;
    if (mean_out) {
      mean_out[token_idx] = mean;
    }
    if (rstd_out) {
      rstd_out[token_idx] = rstd;
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float norm = (common::cuda::Cast<float>(x[i]) - shared_mean) * shared_rstd;
    y[i] = common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[i]) +
                                 common::cuda::Cast<float>(bias[i]));
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  auto dtype = input->Dtype();
  auto device = input->GetDevice();

  auto output = std::make_shared<Tensor>(dims, dtype, device);
  auto mean = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);

  if (num_tokens == 0 || embed_dim == 0) {
    return {output, mean, rstd};
  }

  auto in_ref = input;
  if (embed_dim > 1 && in_ref->Strides().back() != 1) {
    in_ref = in_ref->EnsureContiguous("LayerNormForward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto w_ref = weight;
  if (embed_dim > 1 && w_ref->Strides()[0] != 1) {
    w_ref = w_ref->EnsureContiguous("LayerNormForward",
                                    FallbackReason::kInnerDimNonContiguous);
  }
  auto b_ref = bias;
  if (embed_dim > 1 && b_ref->Strides()[0] != 1) {
    b_ref = b_ref->EnsureContiguous("LayerNormForward",
                                    FallbackReason::kInnerDimNonContiguous);
  }

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = static_cast<int>(num_tokens);

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (in_ref->IsContiguous()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          LayerNormForwardContigKernel<BLOCK_SIZE>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(in_ref->DataPtr()),
                  static_cast<const T *>(w_ref->DataPtr()),
                  static_cast<const T *>(b_ref->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), eps,
                  static_cast<int>(embed_dim));
        },
        "CUDA LayerNormForward");
    return {output, mean, rstd};
  }

  std::vector<int64_t> in_outer_strides(in_ref->Strides().begin(),
                                        in_ref->Strides().end() - 1);
  auto coalesced = CoalesceDimensions(outer_dims, {in_outer_strides});
  if (coalesced.dims.size() > static_cast<size_t>(kMaxLayerNormOuterDims)) {
    in_ref = in_ref->EnsureContiguous("LayerNormForward",
                                      FallbackReason::kUnsupportedRank);
    in_outer_strides.assign(in_ref->Strides().begin(),
                            in_ref->Strides().end() - 1);
    coalesced = CoalesceDimensions(outer_dims, {in_outer_strides});
  }
  OuterStrideMeta in_outer =
      BuildOuterMeta(coalesced.dims, coalesced.strides_list[0]);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        LayerNormForwardKernel<BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(in_ref->DataPtr()),
                static_cast<const T *>(w_ref->DataPtr()),
                static_cast<const T *>(b_ref->DataPtr()),
                static_cast<float *>(mean->DataPtr()),
                static_cast<float *>(rstd->DataPtr()),
                static_cast<T *>(output->DataPtr()), eps,
                static_cast<int>(embed_dim), in_outer);
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int embed_dim,
    OuterStrideMeta in_outer, OuterStrideMeta go_outer) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int64_t token_idx = blockIdx.x;

  const T *input_ptr = input + ComputeOuterOffset(token_idx, in_outer);
  const T *grad_output_ptr =
      grad_output + ComputeOuterOffset(token_idx, go_outer);
  T *grad_input_ptr = grad_input + token_idx * embed_dim;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm = common::cuda::Cast<float>(weight[i]) *
                  common::cuda::Cast<float>(grad_output_ptr[i]);
    float norm =
        (common::cuda::Cast<float>(input_ptr[i]) - mean_val) * rstd_val;
    dnorm_mean += dnorm;
    dnorm_norm_mean += dnorm * norm;
  }

  dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
  dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);

  if (tid == 0) {
    float mean_d = dnorm_mean / embed_dim;
    float norm_d = dnorm_norm_mean / embed_dim;
    shared_mean = mean_d;
    shared_norm = norm_d;
  }
  __syncthreads();

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float norm =
        (common::cuda::Cast<float>(input_ptr[i]) - mean_val) * rstd_val;
    float grad_output_val = common::cuda::Cast<float>(grad_output_ptr[i]);

    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[i]) * grad_output_val - shared_mean -
         norm * shared_norm) *
        rstd_val);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormParameterGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    OuterStrideMeta in_outer, OuterStrideMeta go_outer) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  int feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    const int64_t in_offset =
        ComputeOuterOffset(token_idx, in_outer) + feature_idx;
    const int64_t go_offset =
        ComputeOuterOffset(token_idx, go_outer) + feature_idx;
    float grad_output_val = common::cuda::Cast<float>(grad_output[go_offset]);
    float norm =
        (common::cuda::Cast<float>(input[in_offset]) - mean[token_idx]) *
        rstd[token_idx];
    grad_weight_sum += grad_output_val * norm;
    grad_bias_sum += grad_output_val;
  }

  float grad_weight_reduced =
      BlockReduce(temp_storage_weight).Sum(grad_weight_sum);
  float grad_bias_reduced = BlockReduce(temp_storage_bias).Sum(grad_bias_sum);

  if (threadIdx.x == 0) {
    grad_weight[feature_idx] = common::cuda::Cast<T>(grad_weight_reduced);
    grad_bias[feature_idx] = common::cuda::Cast<T>(grad_bias_reduced);
  }
}

template <int BLOCK_SIZE, int kVec, typename T>
__global__ void LayerNormInputGradStridedVecKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input,
    int64_t num_tokens, int embed_dim, int64_t in_row_stride,
    int64_t go_row_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  const int tid = threadIdx.x;
  const int num_vecs = embed_dim / kVec;
  const auto *w_v = reinterpret_cast<const AlignedVec<T, kVec> *>(weight);

  for (int64_t token_idx = blockIdx.x; token_idx < num_tokens;
       token_idx += gridDim.x) {
    const auto *in_v = reinterpret_cast<const AlignedVec<T, kVec> *>(
        input + token_idx * in_row_stride);
    const auto *go_v = reinterpret_cast<const AlignedVec<T, kVec> *>(
        grad_output + token_idx * go_row_stride);
    auto *gi_v = reinterpret_cast<AlignedVec<T, kVec> *>(grad_input +
                                                         token_idx * embed_dim);

    const float mean_val = mean[token_idx];
    const float rstd_val = rstd[token_idx];

    float dnorm_mean = 0.f;
    float dnorm_norm_mean = 0.f;
    for (int v = tid; v < num_vecs; v += BLOCK_SIZE) {
      const auto xv = in_v[v];
      const auto gov = go_v[v];
      const auto wv = w_v[v];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const float dnorm = common::cuda::Cast<float>(wv.val[k]) *
                            common::cuda::Cast<float>(gov.val[k]);
        const float norm =
            (common::cuda::Cast<float>(xv.val[k]) - mean_val) * rstd_val;
        dnorm_mean += dnorm;
        dnorm_norm_mean += dnorm * norm;
      }
    }

    dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
    dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);
    if (tid == 0) {
      shared_mean = dnorm_mean / embed_dim;
      shared_norm = dnorm_norm_mean / embed_dim;
    }
    __syncthreads();

    const float sm = shared_mean;
    const float sn = shared_norm;
    for (int v = tid; v < num_vecs; v += BLOCK_SIZE) {
      const auto xv = in_v[v];
      const auto gov = go_v[v];
      const auto wv = w_v[v];
      AlignedVec<T, kVec> giv;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const float norm =
            (common::cuda::Cast<float>(xv.val[k]) - mean_val) * rstd_val;
        const float go_val = common::cuda::Cast<float>(gov.val[k]);
        giv.val[k] = common::cuda::Cast<T>(
            (common::cuda::Cast<float>(wv.val[k]) * go_val - sm - norm * sn) *
            rstd_val);
      }
      gi_v[v] = giv;
    }
    __syncthreads();
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradStridedScalarKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input,
    int64_t num_tokens, int embed_dim, int64_t in_row_stride,
    int64_t go_row_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  const int tid = threadIdx.x;
  for (int64_t token_idx = blockIdx.x; token_idx < num_tokens;
       token_idx += gridDim.x) {
    const T *in_ptr = input + token_idx * in_row_stride;
    const T *go_ptr = grad_output + token_idx * go_row_stride;
    T *gi_ptr = grad_input + token_idx * embed_dim;

    const float mean_val = mean[token_idx];
    const float rstd_val = rstd[token_idx];

    float dnorm_mean = 0.f;
    float dnorm_norm_mean = 0.f;
    for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
      const float dnorm = common::cuda::Cast<float>(weight[i]) *
                          common::cuda::Cast<float>(go_ptr[i]);
      const float norm =
          (common::cuda::Cast<float>(in_ptr[i]) - mean_val) * rstd_val;
      dnorm_mean += dnorm;
      dnorm_norm_mean += dnorm * norm;
    }

    dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
    dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);
    if (tid == 0) {
      shared_mean = dnorm_mean / embed_dim;
      shared_norm = dnorm_norm_mean / embed_dim;
    }
    __syncthreads();

    const float sm = shared_mean;
    const float sn = shared_norm;
    for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
      const float norm =
          (common::cuda::Cast<float>(in_ptr[i]) - mean_val) * rstd_val;
      const float go_val = common::cuda::Cast<float>(go_ptr[i]);
      gi_ptr[i] = common::cuda::Cast<T>(
          (common::cuda::Cast<float>(weight[i]) * go_val - sm - norm * sn) *
          rstd_val);
    }
    __syncthreads();
  }
}

template <int kVec, typename TIn, typename TOut>
__global__ void LayerNormParamGradCoalescedVecKernel(
    const TIn *__restrict__ input, const TIn *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    TOut *__restrict__ out_weight, TOut *__restrict__ out_bias,
    int64_t num_tokens, int64_t embed_dim, int64_t in_row_stride,
    int64_t go_row_stride, int64_t split_y) {
  __shared__ float smem_w[kLnTileY][kVec][kLnTileX];
  __shared__ float smem_b[kLnTileY][kVec][kLnTileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_tokens + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end = (row_start + row_chunk < num_tokens)
                              ? (row_start + row_chunk)
                              : num_tokens;
  const int64_t num_vecs = embed_dim / kVec;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kLnTileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kLnTileX;
       col_tile < num_vecs; col_tile += tile_stride) {
    const int64_t v = col_tile + tx;
    float gw[kVec];
    float gb[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      gw[k] = 0.0f;
      gb[k] = 0.0f;
    }
    if (v < num_vecs) {
      const int64_t col_off = v * kVec;
      for (int64_t r = row_start + ty; r < row_end; r += kLnTileY) {
        const float m = mean[r];
        const float rs = rstd[r];
        const auto xv = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(
            input + r * in_row_stride + col_off);
        const auto gov = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(
            grad_output + r * go_row_stride + col_off);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          const float go = common::cuda::Cast<float>(gov.val[k]);
          const float norm = (common::cuda::Cast<float>(xv.val[k]) - m) * rs;
          gw[k] += go * norm;
          gb[k] += go;
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      smem_w[ty][k][tx] = gw[k];
      smem_b[ty][k][tx] = gb[k];
    }
    __syncthreads();

    if (ty == 0 && v < num_vecs) {
      const int64_t out_base = by * embed_dim + v * kVec;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        float sw = 0.0f;
        float sb = 0.0f;
#pragma unroll
        for (int y = 0; y < kLnTileY; ++y) {
          sw += smem_w[y][k][tx];
          sb += smem_b[y][k][tx];
        }
        out_weight[out_base + k] = common::cuda::Cast<TOut>(sw);
        out_bias[out_base + k] = common::cuda::Cast<TOut>(sb);
      }
    }
    __syncthreads();
  }
}

template <typename TIn, typename TOut>
__global__ void LayerNormParamGradCoalescedScalarKernel(
    const TIn *__restrict__ input, const TIn *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    TOut *__restrict__ out_weight, TOut *__restrict__ out_bias,
    int64_t num_tokens, int64_t embed_dim, int64_t in_row_stride,
    int64_t go_row_stride, int64_t split_y) {
  __shared__ float smem_w[kLnTileY][kLnTileX];
  __shared__ float smem_b[kLnTileY][kLnTileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_tokens + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end = (row_start + row_chunk < num_tokens)
                              ? (row_start + row_chunk)
                              : num_tokens;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kLnTileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kLnTileX;
       col_tile < embed_dim; col_tile += tile_stride) {
    const int64_t col = col_tile + tx;
    float gw = 0.0f;
    float gb = 0.0f;
    if (col < embed_dim) {
      for (int64_t r = row_start + ty; r < row_end; r += kLnTileY) {
        const float go =
            common::cuda::Cast<float>(grad_output[r * go_row_stride + col]);
        const float norm =
            (common::cuda::Cast<float>(input[r * in_row_stride + col]) -
             mean[r]) *
            rstd[r];
        gw += go * norm;
        gb += go;
      }
    }
    smem_w[ty][tx] = gw;
    smem_b[ty][tx] = gb;
    __syncthreads();

    if (ty == 0 && col < embed_dim) {
      float sw = 0.0f;
      float sb = 0.0f;
#pragma unroll
      for (int y = 0; y < kLnTileY; ++y) {
        sw += smem_w[y][tx];
        sb += smem_b[y][tx];
      }
      out_weight[by * embed_dim + col] = common::cuda::Cast<TOut>(sw);
      out_bias[by * embed_dim + col] = common::cuda::Cast<TOut>(sb);
    }
    __syncthreads();
  }
}

template <typename TOut>
__global__ void LayerNormParamGradStage2Kernel(
    const float *__restrict__ partial_w, const float *__restrict__ partial_b,
    TOut *__restrict__ grad_weight, TOut *__restrict__ grad_bias,
    int64_t split_y, int64_t embed_dim) {
  __shared__ float smem_w[kLnStage2TileY][kLnStage2TileX];
  __shared__ float smem_b[kLnStage2TileY][kLnStage2TileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kLnStage2TileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kLnStage2TileX;
       col_tile < embed_dim; col_tile += tile_stride) {
    const int64_t col = col_tile + tx;
    float gw = 0.0f;
    float gb = 0.0f;
    if (col < embed_dim) {
      for (int64_t r = ty; r < split_y; r += kLnStage2TileY) {
        gw += partial_w[r * embed_dim + col];
        gb += partial_b[r * embed_dim + col];
      }
    }
    smem_w[ty][tx] = gw;
    smem_b[ty][tx] = gb;
    __syncthreads();

    if (ty == 0 && col < embed_dim) {
      float sw = 0.0f;
      float sb = 0.0f;
#pragma unroll
      for (int y = 0; y < kLnStage2TileY; ++y) {
        sw += smem_w[y][tx];
        sb += smem_b[y][tx];
      }
      grad_weight[col] = common::cuda::Cast<TOut>(sw);
      grad_bias[col] = common::cuda::Cast<TOut>(sb);
    }
    __syncthreads();
  }
}

template <typename T>
void LaunchLayerNormParamGradCoalesced(
    const T *input, const T *grad_output, const float *mean, const float *rstd,
    T *grad_weight, T *grad_bias, int64_t num_tokens, int64_t embed_dim,
    int64_t in_row_stride, int64_t go_row_stride,
    infini_train::core::DeviceGuardImpl *guard_impl,
    infini_train::core::Stream *device_stream, cudaStream_t cuda_stream) {
  constexpr bool kCanVecType = std::is_same_v<T, float> ||
                               std::is_same_v<T, __nv_bfloat16> ||
                               std::is_same_v<T, __half>;
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 8;
  const bool use_vec = kCanVecType && (embed_dim % kVec) == 0 &&
                       IsAligned16(input) && IsAligned16(grad_output) &&
                       IsStrideAligned16<T>(in_row_stride) &&
                       IsStrideAligned16<T>(go_row_stride);

  const int64_t eff_cols = use_vec ? (embed_dim / kVec) : embed_dim;
  const int64_t num_col_blocks = (eff_cols + kLnTileX - 1) / kLnTileX;
  constexpr int64_t kTargetBlocks = 512;
  constexpr int64_t kMinRowsPerBlock = 32;
  constexpr int64_t kMaxSplitY = 256;
  int64_t split_y = 1;
  if (num_tokens > kMinRowsPerBlock) {
    split_y = std::max<int64_t>(
        1, (kTargetBlocks + num_col_blocks - 1) / num_col_blocks);
    split_y = std::min<int64_t>(
        split_y, (num_tokens + kMinRowsPerBlock - 1) / kMinRowsPerBlock);
    split_y =
        std::min<int64_t>(split_y, std::min<int64_t>(num_tokens, kMaxSplitY));
  }

  const dim3 block(kLnTileX, kLnTileY);
  const int64_t gx = std::min<int64_t>(num_col_blocks, kMaxLayerNormGrid);
  const dim3 grid(static_cast<unsigned int>(gx),
                  static_cast<unsigned int>(split_y));

  if (split_y == 1) {
    if constexpr (kCanVecType) {
      if (use_vec) {
        LayerNormParamGradCoalescedVecKernel<kVec, T, T>
            <<<grid, block, 0, cuda_stream>>>(
                input, grad_output, mean, rstd, grad_weight, grad_bias,
                num_tokens, embed_dim, in_row_stride, go_row_stride, 1);
        return;
      }
    }
    LayerNormParamGradCoalescedScalarKernel<T, T>
        <<<grid, block, 0, cuda_stream>>>(
            input, grad_output, mean, rstd, grad_weight, grad_bias, num_tokens,
            embed_dim, in_row_stride, go_row_stride, 1);
    return;
  }

  const size_t half_elems =
      static_cast<size_t>(split_y) * static_cast<size_t>(embed_dim);
  void *tmp_ptr = nullptr;
  guard_impl->MallocAsync(&tmp_ptr, 2ULL * half_elems * sizeof(float),
                          device_stream);
  auto *partial_w = static_cast<float *>(tmp_ptr);
  auto *partial_b = partial_w + half_elems;

  if constexpr (kCanVecType) {
    if (use_vec) {
      LayerNormParamGradCoalescedVecKernel<kVec, T, float>
          <<<grid, block, 0, cuda_stream>>>(
              input, grad_output, mean, rstd, partial_w, partial_b, num_tokens,
              embed_dim, in_row_stride, go_row_stride, split_y);
    } else {
      LayerNormParamGradCoalescedScalarKernel<T, float>
          <<<grid, block, 0, cuda_stream>>>(
              input, grad_output, mean, rstd, partial_w, partial_b, num_tokens,
              embed_dim, in_row_stride, go_row_stride, split_y);
    }
  } else {
    LayerNormParamGradCoalescedScalarKernel<T, float>
        <<<grid, block, 0, cuda_stream>>>(
            input, grad_output, mean, rstd, partial_w, partial_b, num_tokens,
            embed_dim, in_row_stride, go_row_stride, split_y);
  }

  const dim3 block2(kLnStage2TileX, kLnStage2TileY);
  const int64_t gx2 = std::min<int64_t>(
      (embed_dim + kLnStage2TileX - 1) / kLnStage2TileX, kMaxLayerNormGrid);
  LayerNormParamGradStage2Kernel<T>
      <<<static_cast<unsigned int>(gx2), block2, 0, cuda_stream>>>(
          partial_w, partial_b, grad_weight, grad_bias, split_y, embed_dim);
  guard_impl->FreeAsync(tmp_ptr, device_stream);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &bias,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  auto dtype = input->Dtype();
  CHECK(dtype == weight->Dtype() && dtype == bias->Dtype() &&
        mean->Dtype() == DataType::kFLOAT32 &&
        rstd->Dtype() == DataType::kFLOAT32);

  auto device = grad_output->GetDevice();
  auto grad_input = std::make_shared<Tensor>(dims, dtype, device);
  auto grad_weight = std::make_shared<Tensor>(weight->Dims(), dtype, device);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), dtype, device);

  if (num_tokens == 0 || embed_dim == 0) {
    grad_weight->Fill(0);
    grad_bias->Fill(0);
    return {grad_input, grad_weight, grad_bias};
  }

  auto in_ref = input;
  if (embed_dim > 1 && in_ref->Strides().back() != 1) {
    in_ref = in_ref->EnsureContiguous("LayerNormBackward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto go_ref = grad_output;
  if (go_ref->Dtype() != dtype) {
    go_ref = std::make_shared<Tensor>(go_ref->To(dtype));
  }
  if (embed_dim > 1 && go_ref->Strides().back() != 1) {
    go_ref = go_ref->EnsureContiguous("LayerNormBackward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto w_ref = weight;
  if (embed_dim > 1 && w_ref->Strides()[0] != 1) {
    w_ref = w_ref->EnsureContiguous("LayerNormBackward",
                                    FallbackReason::kInnerDimNonContiguous);
  }
  auto mean_ref =
      mean->EnsureContiguous("LayerNormBackward", FallbackReason::kUnadaptedOp);
  auto rstd_ref =
      rstd->EnsureContiguous("LayerNormBackward", FallbackReason::kUnadaptedOp);

  std::vector<int64_t> in_outer_strides(in_ref->Strides().begin(),
                                        in_ref->Strides().end() - 1);
  std::vector<int64_t> go_outer_strides(go_ref->Strides().begin(),
                                        go_ref->Strides().end() - 1);
  auto coalesced =
      CoalesceDimensions(outer_dims, {in_outer_strides, go_outer_strides});
  if (coalesced.dims.size() > static_cast<size_t>(kMaxLayerNormOuterDims)) {
    in_ref = in_ref->EnsureContiguous("LayerNormBackward",
                                      FallbackReason::kUnsupportedRank);
    go_ref = go_ref->EnsureContiguous("LayerNormBackward",
                                      FallbackReason::kUnsupportedRank);
    in_outer_strides.assign(in_ref->Strides().begin(),
                            in_ref->Strides().end() - 1);
    go_outer_strides.assign(go_ref->Strides().begin(),
                            go_ref->Strides().end() - 1);
    coalesced =
        CoalesceDimensions(outer_dims, {in_outer_strides, go_outer_strides});
  }
  OuterStrideMeta in_outer =
      BuildOuterMeta(coalesced.dims, coalesced.strides_list[0]);
  OuterStrideMeta go_outer =
      BuildOuterMeta(coalesced.dims, coalesced.strides_list[1]);

  constexpr int BLOCK_SIZE = 256;
  const int threads_per_block = BLOCK_SIZE;
  const int num_blocks =
      static_cast<int>(std::min<int64_t>(num_tokens, kMaxLayerNormGrid));

  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *device_stream = guard_impl->GetStream(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();

  if (embed_dim < static_cast<int64_t>(grad_weight->NumElements())) {
    grad_weight->Fill(0);
  }
  if (embed_dim < static_cast<int64_t>(grad_bias->NumElements())) {
    grad_bias->Fill(0);
  }

  const bool simple_outer = (in_outer.ndim <= 1 && go_outer.ndim <= 1);
  const int64_t in_row_stride = (in_outer.ndim == 1) ? in_outer.strides[0] : 0;
  const int64_t go_row_stride = (go_outer.ndim == 1) ? go_outer.strides[0] : 0;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(in_ref->DataPtr());
        const auto *go_ptr = static_cast<const T *>(go_ref->DataPtr());
        const auto *mean_ptr = static_cast<const float *>(mean_ref->DataPtr());
        const auto *rstd_ptr = static_cast<const float *>(rstd_ref->DataPtr());
        const auto *w_ptr = static_cast<const T *>(w_ref->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        auto *gw_ptr = static_cast<T *>(grad_weight->DataPtr());
        auto *gb_ptr = static_cast<T *>(grad_bias->DataPtr());

        if (simple_outer) {
          bool launched_vec = false;
          if constexpr (std::is_same_v<T, float> ||
                        std::is_same_v<T, __nv_bfloat16> ||
                        std::is_same_v<T, __half>) {
            constexpr int kVec = std::is_same_v<T, float> ? 4 : 8;
            if ((embed_dim % kVec) == 0 && IsAligned16(in_ptr) &&
                IsAligned16(go_ptr) && IsAligned16(w_ptr) &&
                IsAligned16(gi_ptr) && IsStrideAligned16<T>(in_row_stride) &&
                IsStrideAligned16<T>(go_row_stride)) {
              LayerNormInputGradStridedVecKernel<BLOCK_SIZE, kVec, T>
                  <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                      in_ptr, go_ptr, mean_ptr, rstd_ptr, w_ptr, gi_ptr,
                      num_tokens, static_cast<int>(embed_dim), in_row_stride,
                      go_row_stride);
              launched_vec = true;
            }
          }
          if (!launched_vec) {
            LayerNormInputGradStridedScalarKernel<BLOCK_SIZE, T>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    in_ptr, go_ptr, mean_ptr, rstd_ptr, w_ptr, gi_ptr,
                    num_tokens, static_cast<int>(embed_dim), in_row_stride,
                    go_row_stride);
          }
          LaunchLayerNormParamGradCoalesced(
              in_ptr, go_ptr, mean_ptr, rstd_ptr, gw_ptr, gb_ptr, num_tokens,
              embed_dim, in_row_stride, go_row_stride, guard_impl,
              device_stream, cuda_stream);
        } else {
          LayerNormInputGradKernel<BLOCK_SIZE>
              <<<static_cast<int>(num_tokens), threads_per_block, 0,
                 cuda_stream>>>(in_ptr, go_ptr, mean_ptr, rstd_ptr, w_ptr,
                                gi_ptr, static_cast<int>(embed_dim), in_outer,
                                go_outer);
          LayerNormParameterGradKernel<BLOCK_SIZE>
              <<<static_cast<int>(embed_dim), threads_per_block, 0,
                 cuda_stream>>>(in_ptr, go_ptr, mean_ptr, rstd_ptr, gw_ptr,
                                gb_ptr, num_tokens, in_outer, go_outer);
        }
      },
      "CUDA LayerNormBackward");
  CUDA_CHECK(cudaGetLastError());

  return {grad_input, grad_weight, grad_bias};
}
namespace {

using common::cuda::Cast;

constexpr int kLnBlockSize = 256;
constexpr int kMaxLnBwdBlocks = 256;

int GetMaxLnBwdBlocks(int device_idx) {
  constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> cached[kMaxCachedDevices] = {};
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    const int val = cached[device_idx].load(std::memory_order_relaxed);
    if (val > 0) {
      return val;
    }
  }
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                             device_idx) != cudaSuccess ||
      sm_count <= 0) {
    return kMaxLnBwdBlocks;
  }
  const int blocks = std::clamp(sm_count * 4, kMaxLnBwdBlocks, 1024);
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    cached[device_idx].store(blocks, std::memory_order_relaxed);
  }
  return blocks;
}

template <typename T, int kVec>
__device__ __forceinline__ void LnLoadFloatVec(const T *ptr,
                                               float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
      const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void LnStoreFloatVec(T *ptr,
                                                const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      AlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v;
    } else {
      AlignedVec<float, 4> v0;
      AlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else {
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
  }
}

template <int kWidth>
__device__ __forceinline__ float LnSubWarpAllReduceSum(float val) {
  static_assert(kWidth > 0 && kWidth <= 32 && (kWidth & (kWidth - 1)) == 0,
                "kWidth must be a power of two <= 32");
  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
#pragma unroll
  for (int offset = kWidth / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(full_mask, val, offset, kWidth);
  }
  return val;
}

inline bool LnPtrAlignedTo(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0ULL;
}

template <int kWidth, int kVec, bool kHasHidden, typename TRes, typename THid,
          typename TResOut, typename Tw, typename Ty>
__global__ void ResAddLayerNormFwdSubWarpVecKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, const Tw *__restrict__ bias,
    TResOut *__restrict__ out_res, Ty *__restrict__ out_norm,
    float *__restrict__ mean_out, float *__restrict__ rstd_out,
    int64_t num_tokens, int embed_dim, float eps, float inv_d) {
  constexpr int kRowsPerBlock = kLnBlockSize / kWidth;
  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  float b_reg[kVec];
  if (valid_col) {
    LnLoadFloatVec<Tw, kVec>(weight + col, w_reg);
    LnLoadFloatVec<Tw, kVec>(bias + col, b_reg);
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float s_reg[kVec];
    float sum = 0.0f;
    float sqsum = 0.0f;
    if (valid_row && valid_col) {
      const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
      LnLoadFloatVec<TRes, kVec>(residual + off, s_reg);
      if constexpr (kHasHidden) {
        float h_reg[kVec];
        LnLoadFloatVec<THid, kVec>(hidden + off, h_reg);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          s_reg[j] = Cast<float>(Cast<TResOut>(s_reg[j] + h_reg[j]));
        }
        LnStoreFloatVec<TResOut, kVec>(out_res + off, s_reg);
      }
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        sum += s_reg[j];
        sqsum += s_reg[j] * s_reg[j];
      }
    }

    const float total_sum = LnSubWarpAllReduceSum<kWidth>(sum);
    const float total_sqsum = LnSubWarpAllReduceSum<kWidth>(sqsum);
    if (valid_row) {
      const float mean = total_sum * inv_d;
      const float var = fmaxf(total_sqsum * inv_d - mean * mean, 0.0f);
      const float rstd = rsqrtf(var + eps);
      if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (valid_col) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = (s_reg[j] - mean) * rstd * w_reg[j] + b_reg[j];
        }
        LnStoreFloatVec<Ty, kVec>(
            out_norm + row * static_cast<int64_t>(embed_dim) + col, y_reg);
      }
    }
  }
}

template <int kBlockSize, int kVec, int kMaxIters, bool kHasHidden,
          typename TRes, typename THid, typename TResOut, typename Tw,
          typename Ty>
__global__ void ResAddLayerNormFwdBlockVecKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, const Tw *__restrict__ bias,
    TResOut *__restrict__ out_res, Ty *__restrict__ out_norm,
    float *__restrict__ mean_out, float *__restrict__ rstd_out,
    int64_t num_tokens, int embed_dim, float eps, float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_mean;
  __shared__ typename BlockReduce::TempStorage temp_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
  float b_reg[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LnLoadFloatVec<Tw, kVec>(weight + col, w_reg[it]);
      LnLoadFloatVec<Tw, kVec>(bias + col, b_reg[it]);
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * static_cast<int64_t>(embed_dim);
    float s_reg[kMaxIters][kVec];
    float sum = 0.0f;
    float sqsum = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kBlockSize + tid) * kVec;
      if (col < embed_dim) {
        LnLoadFloatVec<TRes, kVec>(residual + row_off + col, s_reg[it]);
        if constexpr (kHasHidden) {
          float h_reg[kVec];
          LnLoadFloatVec<THid, kVec>(hidden + row_off + col, h_reg);
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            s_reg[it][j] = Cast<float>(Cast<TResOut>(s_reg[it][j] + h_reg[j]));
          }
          LnStoreFloatVec<TResOut, kVec>(out_res + row_off + col, s_reg[it]);
        }
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          sum += s_reg[it][j];
          sqsum += s_reg[it][j] * s_reg[it][j];
        }
      }
    }

    const float total_sum = BlockReduce(temp_mean).Sum(sum);
    const float total_sqsum = BlockReduce(temp_rstd).Sum(sqsum);
    if (tid == 0) {
      const float mean = total_sum * inv_d;
      const float var = fmaxf(total_sqsum * inv_d - mean * mean, 0.0f);
      const float rstd = rsqrtf(var + eps);
      shared_mean = mean;
      shared_rstd = rstd;
      mean_out[row] = mean;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float mean = shared_mean;
    const float rstd = shared_rstd;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = (s_reg[it][j] - mean) * rstd * w_reg[it][j] + b_reg[it][j];
        }
        LnStoreFloatVec<Ty, kVec>(out_norm + row_off + col, y_reg);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <bool kHasHidden, typename TRes, typename THid, typename TResOut,
          typename Tw, typename Ty>
__global__ void ResAddLayerNormFwdGeneralKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, const Tw *__restrict__ bias,
    TResOut *__restrict__ out_res, Ty *__restrict__ out_norm,
    float *__restrict__ mean_out, float *__restrict__ rstd_out,
    int64_t num_tokens, int64_t embed_dim, float eps, float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kLnBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_mean;
  __shared__ typename BlockReduce::TempStorage temp_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * embed_dim;
    float sum = 0.0f;
    float sqsum = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kLnBlockSize) {
      float sf = Cast<float>(residual[row_off + col]);
      if constexpr (kHasHidden) {
        const TResOut so =
            Cast<TResOut>(sf + Cast<float>(hidden[row_off + col]));
        out_res[row_off + col] = so;
        sf = Cast<float>(so);
      }
      sum += sf;
      sqsum += sf * sf;
    }

    const float total_sum = BlockReduce(temp_mean).Sum(sum);
    const float total_sqsum = BlockReduce(temp_rstd).Sum(sqsum);
    if (tid == 0) {
      const float mean = total_sum * inv_d;
      const float var = fmaxf(total_sqsum * inv_d - mean * mean, 0.0f);
      const float rstd = rsqrtf(var + eps);
      shared_mean = mean;
      shared_rstd = rstd;
      mean_out[row] = mean;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float mean = shared_mean;
    const float rstd = shared_rstd;
    for (int64_t col = tid; col < embed_dim; col += kLnBlockSize) {
      const float sf = kHasHidden ? Cast<float>(out_res[row_off + col])
                                  : Cast<float>(residual[row_off + col]);
      out_norm[row_off + col] =
          Cast<Ty>((sf - mean) * rstd * Cast<float>(weight[col]) +
                   Cast<float>(bias[col]));
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <bool kHasHidden, typename TRes, typename THid, typename TResOut,
          typename Tw, typename Ty>
void LaunchResAddLayerNormForward(const TRes *residual, const THid *hidden,
                                  const Tw *weight, const Tw *bias,
                                  TResOut *out_res, Ty *out_norm, float *mean,
                                  float *rstd, int64_t num_tokens,
                                  int64_t embed_dim, float eps,
                                  cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  constexpr int kVec =
      (sizeof(TRes) == 2 && (!kHasHidden || sizeof(THid) == 2) &&
       sizeof(Tw) == 2 && sizeof(Ty) == 2)
          ? 8
          : 4;
  constexpr size_t kRAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TRes));
  constexpr size_t kHAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(THid));
  constexpr size_t kROAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TResOut));
  constexpr size_t kWAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tw));
  constexpr size_t kYAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
  const bool vec_ok =
      (embed_dim % kVec == 0) && embed_dim <= kLnBlockSize * 4 * kVec &&
      LnPtrAlignedTo(residual, kRAlign) &&
      (!kHasHidden || LnPtrAlignedTo(hidden, kHAlign)) &&
      (!kHasHidden || LnPtrAlignedTo(out_res, kROAlign)) &&
      LnPtrAlignedTo(weight, kWAlign) && LnPtrAlignedTo(bias, kWAlign) &&
      LnPtrAlignedTo(out_norm, kYAlign);

  if (vec_ok) {
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;
    auto launch_sw = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kLnBlockSize / kWidth;
      const int grid = static_cast<int>(
          std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                   kMaxLayerNormGrid));
      ResAddLayerNormFwdSubWarpVecKernel<kWidth, kVec, kHasHidden>
          <<<grid, kLnBlockSize, 0, stream>>>(residual, hidden, weight, bias,
                                              out_res, out_norm, mean, rstd,
                                              num_tokens, d, eps, inv_d);
    };
    if (num_vecs <= 8) {
      launch_sw.template operator()<8>();
      return;
    }
    if (num_vecs <= 16) {
      launch_sw.template operator()<16>();
      return;
    }
    if (num_vecs <= 32) {
      launch_sw.template operator()<32>();
      return;
    }
    auto launch_blk = [&]<int kBlockSize, int kMaxIters>() {
      const int grid =
          static_cast<int>(std::min(num_tokens, kMaxLayerNormGrid));
      ResAddLayerNormFwdBlockVecKernel<kBlockSize, kVec, kMaxIters, kHasHidden>
          <<<grid, kBlockSize, 0, stream>>>(residual, hidden, weight, bias,
                                            out_res, out_norm, mean, rstd,
                                            num_tokens, d, eps, inv_d);
    };
    if (num_vecs <= 128) {
      launch_blk.template operator()<128, 1>();
      return;
    }
    if (num_vecs <= 192) {
      launch_blk.template operator()<192, 1>();
      return;
    }
    if (num_vecs <= kLnBlockSize) {
      launch_blk.template operator()<kLnBlockSize, 1>();
      return;
    }
    if (num_vecs <= kLnBlockSize * 2) {
      launch_blk.template operator()<kLnBlockSize, 2>();
      return;
    }
    launch_blk.template operator()<kLnBlockSize, 4>();
    return;
  }

  const int grid = static_cast<int>(std::min(num_tokens, kMaxLayerNormGrid));
  ResAddLayerNormFwdGeneralKernel<kHasHidden>
      <<<grid, kLnBlockSize, 0, stream>>>(residual, hidden, weight, bias,
                                          out_res, out_norm, mean, rstd,
                                          num_tokens, embed_dim, eps, inv_d);
}

template <int kWidth, int kVec, bool kHasAux, typename Tx, typename Ty,
          typename TAux, typename TGo = Ty>
__global__ void ResAddLayerNormBwdSubWarpPersistentKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    const TGo *__restrict__ grad_norm, const Ty *grad_res, Ty *grad_res_total,
    TAux *__restrict__ grad_aux, float *__restrict__ partial_gw,
    float *__restrict__ partial_gb, int64_t num_tokens, int embed_dim,
    float inv_d) {
  constexpr int kRowsPerBlock = kLnBlockSize / kWidth;
  constexpr int kMaxCols = kWidth * kVec;
  __shared__ float smem_gw[kRowsPerBlock][kMaxCols];
  __shared__ float smem_gb[kRowsPerBlock][kMaxCols];

  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  float gw_acc[kVec];
  float gb_acc[kVec];
  if (valid_col) {
    LnLoadFloatVec<Ty, kVec>(weight + col, w_reg);
  }
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    gw_acc[j] = 0.0f;
    gb_acc[j] = 0.0f;
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float x_reg[kVec];
    float g_reg[kVec];
    float dnorm_sum = 0.0f;
    float dnorm_norm_sum = 0.0f;
    float m = 0.0f;
    float rs = 0.0f;
    if (valid_row) {
      m = mean_in[row];
      rs = rstd_in[row];
      if (valid_col) {
        const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
        LnLoadFloatVec<Tx, kVec>(out_res + off, x_reg);
        LnLoadFloatVec<TGo, kVec>(grad_norm + off, g_reg);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          const float norm = (x_reg[j] - m) * rs;
          const float dnorm = w_reg[j] * g_reg[j];
          dnorm_sum += dnorm;
          dnorm_norm_sum += dnorm * norm;
          gw_acc[j] += g_reg[j] * norm;
          gb_acc[j] += g_reg[j];
          x_reg[j] = norm;
        }
      }
    }

    const float sm = LnSubWarpAllReduceSum<kWidth>(dnorm_sum) * inv_d;
    const float sn = LnSubWarpAllReduceSum<kWidth>(dnorm_norm_sum) * inv_d;
    if (valid_row && valid_col) {
      const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
      float gr_reg[kVec];
      if (grad_res != nullptr) {
        LnLoadFloatVec<Ty, kVec>(grad_res + off, gr_reg);
      }
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        float dx = (w_reg[j] * g_reg[j] - sm - x_reg[j] * sn) * rs;
        if (grad_res != nullptr) {
          dx += gr_reg[j];
        }
        g_reg[j] = dx;
      }
      LnStoreFloatVec<Ty, kVec>(grad_res_total + off, g_reg);
      if constexpr (kHasAux) {
        LnStoreFloatVec<TAux, kVec>(grad_aux + off, g_reg);
      }
    }
  }

  if (valid_col) {
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      smem_gw[sub_id][col + j] = gw_acc[j];
      smem_gb[sub_id][col + j] = gb_acc[j];
    }
  }
  __syncthreads();

  for (int c = tid; c < embed_dim; c += kLnBlockSize) {
    float sw = 0.0f;
    float sb = 0.0f;
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      sw += smem_gw[r][c];
      sb += smem_gb[r][c];
    }
    const size_t idx = static_cast<size_t>(blockIdx.x) * embed_dim + c;
    partial_gw[idx] = sw;
    partial_gb[idx] = sb;
  }
}

template <int kBlockSize, int kVec, int kMaxIters, bool kHasAux, typename Tx,
          typename Ty, typename TAux, typename TGo = Ty>
__global__ void ResAddLayerNormBwdBlockPersistentKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    const TGo *__restrict__ grad_norm, const Ty *grad_res, Ty *grad_res_total,
    TAux *__restrict__ grad_aux, float *__restrict__ partial_gw,
    float *__restrict__ partial_gb, int64_t num_tokens, int embed_dim,
    float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_mean;
  __shared__ typename BlockReduce::TempStorage temp_norm;
  __shared__ float shared_sm;
  __shared__ float shared_sn;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
  float gw_acc[kMaxIters][kVec];
  float gb_acc[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LnLoadFloatVec<Ty, kVec>(weight + col, w_reg[it]);
    }
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      gw_acc[it][j] = 0.0f;
      gb_acc[it][j] = 0.0f;
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * static_cast<int64_t>(embed_dim);
    const float m = mean_in[row];
    const float rs = rstd_in[row];
    float norm_reg[kMaxIters][kVec];
    float g_reg[kMaxIters][kVec];
    float dnorm_sum = 0.0f;
    float dnorm_norm_sum = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kBlockSize + tid) * kVec;
      if (col < embed_dim) {
        LnLoadFloatVec<Tx, kVec>(out_res + row_off + col, norm_reg[it]);
        LnLoadFloatVec<TGo, kVec>(grad_norm + row_off + col, g_reg[it]);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          const float norm = (norm_reg[it][j] - m) * rs;
          const float dnorm = w_reg[it][j] * g_reg[it][j];
          dnorm_sum += dnorm;
          dnorm_norm_sum += dnorm * norm;
          gw_acc[it][j] += g_reg[it][j] * norm;
          gb_acc[it][j] += g_reg[it][j];
          norm_reg[it][j] = norm;
        }
      }
    }

    const float tot_m = BlockReduce(temp_mean).Sum(dnorm_sum);
    const float tot_n = BlockReduce(temp_norm).Sum(dnorm_norm_sum);
    if (tid == 0) {
      shared_sm = tot_m * inv_d;
      shared_sn = tot_n * inv_d;
    }
    __syncthreads();

    const float sm = shared_sm;
    const float sn = shared_sn;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float gr_reg[kVec];
        if (grad_res != nullptr) {
          LnLoadFloatVec<Ty, kVec>(grad_res + row_off + col, gr_reg);
        }
        float gx_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          float dx =
              (w_reg[it][j] * g_reg[it][j] - sm - norm_reg[it][j] * sn) * rs;
          if (grad_res != nullptr) {
            dx += gr_reg[j];
          }
          gx_reg[j] = dx;
        }
        LnStoreFloatVec<Ty, kVec>(grad_res_total + row_off + col, gx_reg);
        if constexpr (kHasAux) {
          LnStoreFloatVec<TAux, kVec>(grad_aux + row_off + col, gx_reg);
        }
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }

  const size_t base = static_cast<size_t>(blockIdx.x) * embed_dim;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LnStoreFloatVec<float, kVec>(partial_gw + base + col, gw_acc[it]);
      LnStoreFloatVec<float, kVec>(partial_gb + base + col, gb_acc[it]);
    }
  }
}

template <bool kHasAux, typename Tx, typename Ty, typename TAux,
          typename TGo = Ty>
__global__ void ResAddLayerNormBwdInputGeneralKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    const TGo *__restrict__ grad_norm, const Ty *grad_res, Ty *grad_res_total,
    TAux *__restrict__ grad_aux, int64_t num_tokens, int64_t embed_dim,
    float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kLnBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_mean;
  __shared__ typename BlockReduce::TempStorage temp_norm;
  __shared__ float shared_sm;
  __shared__ float shared_sn;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * embed_dim;
    const float m = mean_in[row];
    const float rs = rstd_in[row];
    float dnorm_sum = 0.0f;
    float dnorm_norm_sum = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kLnBlockSize) {
      const float norm = (Cast<float>(out_res[row_off + col]) - m) * rs;
      const float dnorm =
          Cast<float>(weight[col]) * Cast<float>(grad_norm[row_off + col]);
      dnorm_sum += dnorm;
      dnorm_norm_sum += dnorm * norm;
    }
    const float tot_m = BlockReduce(temp_mean).Sum(dnorm_sum);
    const float tot_n = BlockReduce(temp_norm).Sum(dnorm_norm_sum);
    if (tid == 0) {
      shared_sm = tot_m * inv_d;
      shared_sn = tot_n * inv_d;
    }
    __syncthreads();

    const float sm = shared_sm;
    const float sn = shared_sn;
    for (int64_t col = tid; col < embed_dim; col += kLnBlockSize) {
      const float norm = (Cast<float>(out_res[row_off + col]) - m) * rs;
      float dx =
          (Cast<float>(weight[col]) * Cast<float>(grad_norm[row_off + col]) -
           sm - norm * sn) *
          rs;
      if (grad_res != nullptr) {
        dx += Cast<float>(grad_res[row_off + col]);
      }
      grad_res_total[row_off + col] = Cast<Ty>(dx);
      if constexpr (kHasAux) {
        grad_aux[row_off + col] = Cast<TAux>(dx);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename Tx, typename Ty, typename TGo = Ty>
__global__ void ResAddLayerNormBwdParamGeneralKernel(
    const Tx *__restrict__ out_res, const float *__restrict__ mean_in,
    const float *__restrict__ rstd_in, const TGo *__restrict__ grad_norm,
    Ty *__restrict__ grad_weight, Ty *__restrict__ grad_bias,
    int64_t num_tokens, int64_t embed_dim) {
  using BlockReduce = cub::BlockReduce<float, kLnBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_w;
  __shared__ typename BlockReduce::TempStorage temp_b;
  const int tid = threadIdx.x;
  for (int64_t col = blockIdx.x; col < embed_dim; col += gridDim.x) {
    float sw = 0.0f;
    float sb = 0.0f;
    for (int64_t row = tid; row < num_tokens; row += kLnBlockSize) {
      const float go = Cast<float>(grad_norm[row * embed_dim + col]);
      const float norm =
          (Cast<float>(out_res[row * embed_dim + col]) - mean_in[row]) *
          rstd_in[row];
      sw += go * norm;
      sb += go;
    }
    const float tw = BlockReduce(temp_w).Sum(sw);
    const float tb = BlockReduce(temp_b).Sum(sb);
    if (tid == 0) {
      grad_weight[col] = Cast<Ty>(tw);
      grad_bias[col] = Cast<Ty>(tb);
    }
    __syncthreads();
  }
}

template <bool kHasAux, typename Tx, typename Ty, typename TAux,
          typename TGo = Ty>
void LaunchResAddLayerNormBackward(
    const Tx *out_res, const Ty *weight, const float *mean, const float *rstd,
    const TGo *grad_norm, const Ty *grad_res, Ty *grad_res_total,
    Ty *grad_weight, Ty *grad_bias, TAux *grad_aux, int64_t num_tokens,
    int64_t embed_dim, int max_bwd_blocks,
    infini_train::core::DeviceGuardImpl *guard_impl,
    infini_train::core::Stream *device_stream, cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  constexpr int kVec =
      ((std::is_same_v<Tx, float> && std::is_same_v<Ty, float>) ||
       !std::is_same_v<TGo, Ty>)
          ? 4
          : 8;
  constexpr size_t kXAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tx));
  constexpr size_t kYAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
  constexpr size_t kGoAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TGo));
  constexpr size_t kAAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TAux));
  const bool vec_ok =
      (embed_dim % kVec == 0) && embed_dim <= 4096 &&
      embed_dim <= kLnBlockSize * 4 * kVec &&
      LnPtrAlignedTo(out_res, kXAlign) && LnPtrAlignedTo(weight, kYAlign) &&
      LnPtrAlignedTo(grad_norm, kGoAlign) &&
      LnPtrAlignedTo(grad_res_total, kYAlign) &&
      (grad_res == nullptr || LnPtrAlignedTo(grad_res, kYAlign)) &&
      (!kHasAux || LnPtrAlignedTo(grad_aux, kAAlign));

  if (vec_ok) {
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;
    auto run_stage2 = [&](int num_parts, const float *pw, const float *pb) {
      const dim3 block(kLnStage2TileX, kLnStage2TileY);
      const int64_t gx2 = std::min<int64_t>(
          (embed_dim + kLnStage2TileX - 1) / kLnStage2TileX, kMaxLayerNormGrid);
      LayerNormParamGradStage2Kernel<Ty>
          <<<static_cast<unsigned int>(gx2), block, 0, stream>>>(
              pw, pb, grad_weight, grad_bias, num_parts, embed_dim);
    };
    auto launch_sw = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kLnBlockSize / kWidth;
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                      static_cast<int64_t>(max_bwd_blocks))));
      const size_t half_elems =
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim);
      void *tmp = nullptr;
      guard_impl->MallocAsync(&tmp, 2ULL * half_elems * sizeof(float),
                              device_stream);
      auto *pw = static_cast<float *>(tmp);
      auto *pb = pw + half_elems;
      ResAddLayerNormBwdSubWarpPersistentKernel<kWidth, kVec, kHasAux, Tx, Ty,
                                                TAux, TGo>
          <<<num_parts, kLnBlockSize, 0, stream>>>(
              out_res, weight, mean, rstd, grad_norm, grad_res, grad_res_total,
              grad_aux, pw, pb, num_tokens, d, inv_d);
      run_stage2(num_parts, pw, pb);
      guard_impl->FreeAsync(tmp, device_stream);
    };
    if (num_vecs <= 8) {
      launch_sw.template operator()<8>();
      return;
    }
    if (num_vecs <= 16) {
      launch_sw.template operator()<16>();
      return;
    }
    if (num_vecs <= 32) {
      launch_sw.template operator()<32>();
      return;
    }
    auto launch_blk = [&]<int kBlockSize, int kMaxIters>() {
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(num_tokens, static_cast<int64_t>(max_bwd_blocks))));
      const size_t half_elems =
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim);
      void *tmp = nullptr;
      guard_impl->MallocAsync(&tmp, 2ULL * half_elems * sizeof(float),
                              device_stream);
      auto *pw = static_cast<float *>(tmp);
      auto *pb = pw + half_elems;
      ResAddLayerNormBwdBlockPersistentKernel<kBlockSize, kVec, kMaxIters,
                                              kHasAux, Tx, Ty, TAux, TGo>
          <<<num_parts, kBlockSize, 0, stream>>>(
              out_res, weight, mean, rstd, grad_norm, grad_res, grad_res_total,
              grad_aux, pw, pb, num_tokens, d, inv_d);
      run_stage2(num_parts, pw, pb);
      guard_impl->FreeAsync(tmp, device_stream);
    };
    if (num_vecs <= 128) {
      launch_blk.template operator()<128, 1>();
      return;
    }
    if (num_vecs <= 192) {
      launch_blk.template operator()<192, 1>();
      return;
    }
    if (num_vecs <= kLnBlockSize) {
      launch_blk.template operator()<kLnBlockSize, 1>();
      return;
    }
    if (num_vecs <= kLnBlockSize * 2) {
      launch_blk.template operator()<kLnBlockSize, 2>();
      return;
    }
    launch_blk.template operator()<kLnBlockSize, 4>();
    return;
  }

  const int in_grid = static_cast<int>(std::min(num_tokens, kMaxLayerNormGrid));
  ResAddLayerNormBwdInputGeneralKernel<kHasAux, Tx, Ty, TAux, TGo>
      <<<in_grid, kLnBlockSize, 0, stream>>>(
          out_res, weight, mean, rstd, grad_norm, grad_res, grad_res_total,
          grad_aux, num_tokens, embed_dim, inv_d);
  if constexpr (std::is_same_v<Tx, Ty> && std::is_same_v<TGo, Ty>) {
    LaunchLayerNormParamGradCoalesced(
        out_res, grad_norm, mean, rstd, grad_weight, grad_bias, num_tokens,
        embed_dim, embed_dim, embed_dim, guard_impl, device_stream, stream);
  } else {
    const int w_grid = static_cast<int>(std::min(embed_dim, kMaxLayerNormGrid));
    ResAddLayerNormBwdParamGeneralKernel<Tx, Ty, TGo>
        <<<w_grid, kLnBlockSize, 0, stream>>>(out_res, mean, rstd, grad_norm,
                                              grad_weight, grad_bias,
                                              num_tokens, embed_dim);
  }
}

template <typename Fn>
bool TryDispatchLnResAddFwd(DataType r_dt, DataType h_dt, DataType w_dt,
                            DataType y_dt, Fn &&fn) {
  constexpr auto kF32 = DataType::kFLOAT32;
  constexpr auto kBF16 = DataType::kBFLOAT16;
  constexpr auto kFP16 = DataType::kFLOAT16;
  if (r_dt == kF32 && h_dt == kF32 && w_dt == kF32 && y_dt == kF32) {
    fn.template operator()<float, float, float, float, float>();
    return true;
  }
  if (r_dt == kBF16 && h_dt == kBF16 && w_dt == kBF16 && y_dt == kBF16) {
    fn.template operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16,
                           nv_bfloat16>();
    return true;
  }
  if (r_dt == kFP16 && h_dt == kFP16 && w_dt == kFP16 && y_dt == kFP16) {
    fn.template operator()<half, half, half, half, half>();
    return true;
  }
  if (w_dt == kF32) {
    if (r_dt == kF32 && h_dt == kF32 && y_dt == kBF16) {
      fn.template operator()<float, float, float, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kF32 && y_dt == kFP16) {
      fn.template operator()<float, float, float, float, half>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kBF16 && y_dt == kF32) {
      fn.template operator()<float, nv_bfloat16, float, float, float>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kBF16 && y_dt == kBF16) {
      fn.template operator()<float, nv_bfloat16, float, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kFP16 && y_dt == kF32) {
      fn.template operator()<float, half, float, float, float>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kFP16 && y_dt == kFP16) {
      fn.template operator()<float, half, float, float, half>();
      return true;
    }
    if (r_dt == kBF16 && h_dt == kBF16 && y_dt == kF32) {
      fn.template
      operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, float, float>();
      return true;
    }
    if (r_dt == kBF16 && h_dt == kBF16 && y_dt == kBF16) {
      fn.template
      operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kFP16 && h_dt == kFP16 && y_dt == kF32) {
      fn.template operator()<half, half, half, float, float>();
      return true;
    }
    if (r_dt == kFP16 && h_dt == kFP16 && y_dt == kFP16) {
      fn.template operator()<half, half, half, float, half>();
      return true;
    }
  }
  return false;
}

template <typename Fn>
void DispatchLnBwdDtypes(DataType in_dtype, DataType out_dtype, Fn &&fn,
                         const char *ctx) {
  if (in_dtype == DataType::kFLOAT32 && out_dtype == DataType::kFLOAT32) {
    fn.template operator()<float, float>();
  } else if (in_dtype == DataType::kBFLOAT16 &&
             out_dtype == DataType::kFLOAT32) {
    fn.template operator()<nv_bfloat16, float>();
  } else if (in_dtype == DataType::kFLOAT16 &&
             out_dtype == DataType::kFLOAT32) {
    fn.template operator()<half, float>();
  } else if (in_dtype == DataType::kBFLOAT16 &&
             out_dtype == DataType::kBFLOAT16) {
    fn.template operator()<nv_bfloat16, nv_bfloat16>();
  } else if (in_dtype == DataType::kFLOAT16 &&
             out_dtype == DataType::kFLOAT16) {
    fn.template operator()<half, half>();
  } else {
    LOG_LOC(FATAL, std::string(ctx) + ": unsupported dtype combination");
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForwardWithDtype(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias, const float eps,
                          const DataType out_dtype) {
  if (out_dtype == input->Dtype()) {
    return LayerNormForward(input, weight, bias, eps);
  }
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2U);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);
  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());
  const Device device = input->GetDevice();

  auto is_fp = [](DataType dt) {
    return dt == DataType::kFLOAT32 || dt == DataType::kBFLOAT16 ||
           dt == DataType::kFLOAT16;
  };
  if (num_tokens == 0 || embed_dim == 0) {
    return {std::make_shared<Tensor>(dims, out_dtype, device),
            std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device),
            std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device)};
  }
  if (!is_fp(input->Dtype()) || !is_fp(weight->Dtype()) ||
      !is_fp(bias->Dtype()) || !is_fp(out_dtype)) {
    auto [out, mean, rstd] = LayerNormForward(input, weight, bias, eps);
    return {std::make_shared<Tensor>(out->To(out_dtype)), mean, rstd};
  }

  auto in_ref = input->EnsureContiguous("LayerNormForwardWithDtype",
                                        FallbackReason::kUnadaptedOp);
  auto w_ref = weight->EnsureContiguous("LayerNormForwardWithDtype",
                                        FallbackReason::kUnadaptedOp);
  auto b_ref = bias->EnsureContiguous("LayerNormForwardWithDtype",
                                      FallbackReason::kUnadaptedOp);
  const DataType wb_dt = PromoteDataTypes(
      in_ref->Dtype(), PromoteDataTypes(w_ref->Dtype(), b_ref->Dtype()));
  if (w_ref->Dtype() != wb_dt) {
    w_ref = std::make_shared<Tensor>(w_ref->To(wb_dt));
  }
  if (b_ref->Dtype() != wb_dt) {
    b_ref = std::make_shared<Tensor>(b_ref->To(wb_dt));
  }

  auto output = std::make_shared<Tensor>(dims, out_dtype, device);
  auto mean = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const bool ok = TryDispatchLnResAddFwd(
      in_ref->Dtype(), in_ref->Dtype(), w_ref->Dtype(), out_dtype,
      [&]<typename TRes, typename THid, typename TResOut, typename Tw,
          typename Ty>() {
        LaunchResAddLayerNormForward<false, TRes, THid, TResOut, Tw, Ty>(
            static_cast<const TRes *>(in_ref->DataPtr()), nullptr,
            static_cast<const Tw *>(w_ref->DataPtr()),
            static_cast<const Tw *>(b_ref->DataPtr()), nullptr,
            static_cast<Ty *>(output->DataPtr()),
            static_cast<float *>(mean->DataPtr()),
            static_cast<float *>(rstd->DataPtr()), num_tokens, embed_dim, eps,
            stream);
      });
  if (!ok) {
    auto [out, m, r] = LayerNormForward(input, weight, bias, eps);
    return {std::make_shared<Tensor>(out->To(out_dtype)), m, r};
  }
  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ResidualAddLayerNormForward(const std::shared_ptr<Tensor> &residual,
                            const std::shared_ptr<Tensor> &hidden,
                            const std::shared_ptr<Tensor> &weight,
                            const std::shared_ptr<Tensor> &bias,
                            const float eps, const DataType out_dtype) {
  const auto &dims = residual->Dims();
  CHECK_GE(dims.size(), 2U);
  CHECK(dims == hidden->Dims());
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  const DataType res_dtype =
      PromoteDataTypes(residual->Dtype(), hidden->Dtype());
  const Device device = residual->GetDevice();
  auto out_res = std::make_shared<Tensor>(dims, res_dtype, device);
  auto out_norm = std::make_shared<Tensor>(dims, out_dtype, device);
  auto mean = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  if (num_tokens == 0 || embed_dim == 0) {
    return {out_res, out_norm, mean, rstd};
  }

  auto r_ref = residual->EnsureContiguous("ResidualAddLayerNormForward",
                                          FallbackReason::kUnadaptedOp);
  auto h_ref = hidden->EnsureContiguous("ResidualAddLayerNormForward",
                                        FallbackReason::kUnadaptedOp);
  auto w_ref = weight->EnsureContiguous("ResidualAddLayerNormForward",
                                        FallbackReason::kUnadaptedOp);
  auto b_ref = bias->EnsureContiguous("ResidualAddLayerNormForward",
                                      FallbackReason::kUnadaptedOp);
  if ((r_ref->Dtype() == DataType::kFLOAT16 &&
       h_ref->Dtype() == DataType::kBFLOAT16) ||
      (r_ref->Dtype() == DataType::kBFLOAT16 &&
       h_ref->Dtype() == DataType::kFLOAT16)) {
    r_ref = std::make_shared<Tensor>(r_ref->To(DataType::kFLOAT32));
    h_ref = std::make_shared<Tensor>(h_ref->To(DataType::kFLOAT32));
  } else if (r_ref->Dtype() != DataType::kFLOAT32 &&
             h_ref->Dtype() == DataType::kFLOAT32) {
    std::swap(r_ref, h_ref);
  }
  const DataType promoted = PromoteDataTypes(
      res_dtype, PromoteDataTypes(w_ref->Dtype(), b_ref->Dtype()));
  if (w_ref->Dtype() != promoted) {
    w_ref = std::make_shared<Tensor>(w_ref->To(promoted));
  }
  if (b_ref->Dtype() != promoted) {
    b_ref = std::make_shared<Tensor>(b_ref->To(promoted));
  }

  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto launch =
      [&](const std::shared_ptr<Tensor> &rr, const std::shared_ptr<Tensor> &hh,
          const std::shared_ptr<Tensor> &ww, const std::shared_ptr<Tensor> &bb,
          const std::shared_ptr<Tensor> &yy) {
        return TryDispatchLnResAddFwd(
            rr->Dtype(), hh->Dtype(), ww->Dtype(), yy->Dtype(),
            [&]<typename TRes, typename THid, typename TResOut, typename Tw,
                typename Ty>() {
              LaunchResAddLayerNormForward<true, TRes, THid, TResOut, Tw, Ty>(
                  static_cast<const TRes *>(rr->DataPtr()),
                  static_cast<const THid *>(hh->DataPtr()),
                  static_cast<const Tw *>(ww->DataPtr()),
                  static_cast<const Tw *>(bb->DataPtr()),
                  static_cast<TResOut *>(out_res->DataPtr()),
                  static_cast<Ty *>(yy->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()), num_tokens, embed_dim,
                  eps, stream);
            });
      };

  if (!launch(r_ref, h_ref, w_ref, b_ref, out_norm)) {
    auto w_f32 = w_ref->Dtype() == DataType::kFLOAT32
                     ? w_ref
                     : std::make_shared<Tensor>(w_ref->To(DataType::kFLOAT32));
    auto b_f32 = b_ref->Dtype() == DataType::kFLOAT32
                     ? b_ref
                     : std::make_shared<Tensor>(b_ref->To(DataType::kFLOAT32));
    auto y_f32 = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
    CHECK(launch(r_ref, h_ref, w_f32, b_f32, y_f32))
        << "CUDA ResidualAddLayerNormForward: unsupported dtype combination";
    out_norm = std::make_shared<Tensor>(y_f32->To(out_dtype));
  }
  return {out_res, out_norm, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ResidualAddLayerNormBackward(
    const std::shared_ptr<Tensor> &out_res,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &mean, const std::shared_ptr<Tensor> &rstd,
    const std::shared_ptr<Tensor> &grad_norm,
    const std::shared_ptr<Tensor> &grad_res, const bool emit_aux_cast,
    const DataType aux_cast_dtype, const bool allow_inplace) {
  const auto &dims = out_res->Dims();
  CHECK_GE(dims.size(), 2U);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);
  CHECK(mean->Dtype() == DataType::kFLOAT32 &&
        rstd->Dtype() == DataType::kFLOAT32);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  DataType res_grad_dtype = PromoteDataTypes(
      out_res->Dtype(),
      PromoteDataTypes(weight->Dtype(),
                       PromoteDataTypes(bias->Dtype(), grad_norm->Dtype())));
  if (grad_res) {
    res_grad_dtype = PromoteDataTypes(res_grad_dtype, grad_res->Dtype());
  }
  const Device device = grad_norm->GetDevice();

  std::shared_ptr<Tensor> gr_ref;
  if (grad_res) {
    gr_ref = grad_res->EnsureContiguous("ResidualAddLayerNormBackward",
                                        FallbackReason::kUnadaptedOp);
    if (gr_ref->Dtype() != res_grad_dtype) {
      gr_ref = std::make_shared<Tensor>(gr_ref->To(res_grad_dtype));
    }
  }
  const bool can_inplace =
      allow_inplace && grad_res && gr_ref.get() == grad_res.get() &&
      gr_ref->Dtype() == res_grad_dtype && gr_ref->IsContiguous();
  auto grad_res_total =
      can_inplace ? gr_ref
                  : std::make_shared<Tensor>(dims, res_grad_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), res_grad_dtype, device);
  auto grad_bias =
      std::make_shared<Tensor>(bias->Dims(), res_grad_dtype, device);
  const bool want_aux = emit_aux_cast &&
                        (aux_cast_dtype == DataType::kBFLOAT16 ||
                         aux_cast_dtype == DataType::kFLOAT16) &&
                        aux_cast_dtype != res_grad_dtype;
  const bool fuse_aux = want_aux && res_grad_dtype == DataType::kFLOAT32;
  std::shared_ptr<Tensor> grad_aux =
      fuse_aux ? std::make_shared<Tensor>(dims, aux_cast_dtype, device)
               : nullptr;

  if (num_tokens == 0 || embed_dim == 0) {
    grad_weight->Fill(0);
    grad_bias->Fill(0);
    if (want_aux && !grad_aux) {
      grad_aux = std::make_shared<Tensor>(dims, aux_cast_dtype, device);
    }
    return {grad_res_total, grad_weight, grad_bias, grad_aux};
  }
  if (embed_dim < static_cast<int64_t>(grad_weight->NumElements())) {
    grad_weight->Fill(0);
  }
  if (embed_dim < static_cast<int64_t>(grad_bias->NumElements())) {
    grad_bias->Fill(0);
  }

  auto in_ref = out_res->EnsureContiguous("ResidualAddLayerNormBackward",
                                          FallbackReason::kUnadaptedOp);
  if (in_ref->Dtype() != res_grad_dtype &&
      res_grad_dtype != DataType::kFLOAT32) {
    in_ref = std::make_shared<Tensor>(in_ref->To(res_grad_dtype));
  }
  auto go_ref = grad_norm->EnsureContiguous("ResidualAddLayerNormBackward",
                                            FallbackReason::kUnadaptedOp);
  const bool direct_go = (go_ref->Dtype() != res_grad_dtype) &&
                         res_grad_dtype == DataType::kFLOAT32 &&
                         (go_ref->Dtype() == DataType::kBFLOAT16 ||
                          go_ref->Dtype() == DataType::kFLOAT16);
  if (go_ref->Dtype() != res_grad_dtype && !direct_go) {
    go_ref = std::make_shared<Tensor>(go_ref->To(res_grad_dtype));
  }
  auto w_ref = weight->EnsureContiguous("ResidualAddLayerNormBackward",
                                        FallbackReason::kUnadaptedOp);
  if (w_ref->Dtype() != res_grad_dtype) {
    w_ref = std::make_shared<Tensor>(w_ref->To(res_grad_dtype));
  }
  auto mean_ref = mean->EnsureContiguous("ResidualAddLayerNormBackward",
                                         FallbackReason::kUnadaptedOp);
  auto rstd_ref = rstd->EnsureContiguous("ResidualAddLayerNormBackward",
                                         FallbackReason::kUnadaptedOp);

  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *device_stream = guard_impl->GetStream(device);
  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();

  DispatchLnBwdDtypes(
      in_ref->Dtype(), res_grad_dtype,
      [&]<typename Tx, typename Ty>() {
        const auto *in_ptr = static_cast<const Tx *>(in_ref->DataPtr());
        const auto *w_ptr = static_cast<const Ty *>(w_ref->DataPtr());
        const auto *m_ptr = static_cast<const float *>(mean_ref->DataPtr());
        const auto *rs_ptr = static_cast<const float *>(rstd_ref->DataPtr());
        const auto *gr_ptr =
            gr_ref ? static_cast<const Ty *>(gr_ref->DataPtr()) : nullptr;
        auto *gt_ptr = static_cast<Ty *>(grad_res_total->DataPtr());
        auto *gw_ptr = static_cast<Ty *>(grad_weight->DataPtr());
        auto *gb_ptr = static_cast<Ty *>(grad_bias->DataPtr());
        const int max_bwd_blocks = GetMaxLnBwdBlocks(device.index());
        auto dispatch_go = [&]<typename TGo>() {
          const auto *go_ptr = static_cast<const TGo *>(go_ref->DataPtr());
          if (fuse_aux) {
            if (aux_cast_dtype == DataType::kBFLOAT16) {
              LaunchResAddLayerNormBackward<true, Tx, Ty, nv_bfloat16, TGo>(
                  in_ptr, w_ptr, m_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr,
                  gb_ptr, static_cast<nv_bfloat16 *>(grad_aux->DataPtr()),
                  num_tokens, embed_dim, max_bwd_blocks, guard_impl,
                  device_stream, stream);
            } else {
              LaunchResAddLayerNormBackward<true, Tx, Ty, half, TGo>(
                  in_ptr, w_ptr, m_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr,
                  gb_ptr, static_cast<half *>(grad_aux->DataPtr()), num_tokens,
                  embed_dim, max_bwd_blocks, guard_impl, device_stream, stream);
            }
          } else {
            LaunchResAddLayerNormBackward<false, Tx, Ty, float, TGo>(
                in_ptr, w_ptr, m_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr,
                gb_ptr, nullptr, num_tokens, embed_dim, max_bwd_blocks,
                guard_impl, device_stream, stream);
          }
        };
        if (direct_go && go_ref->Dtype() == DataType::kBFLOAT16) {
          dispatch_go.template operator()<nv_bfloat16>();
        } else if (direct_go && go_ref->Dtype() == DataType::kFLOAT16) {
          dispatch_go.template operator()<half>();
        } else {
          dispatch_go.template operator()<Ty>();
        }
      },
      "CUDA ResidualAddLayerNormBackward");

  if (want_aux && !grad_aux) {
    grad_aux = std::make_shared<Tensor>(grad_res_total->To(aux_cast_dtype));
  }
  return {grad_res_total, grad_weight, grad_bias, grad_aux};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForwardWithDtype)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)
REGISTER_CUDA_LAYERNORM_KERNEL(ResidualAddLayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(ResidualAddLayerNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
