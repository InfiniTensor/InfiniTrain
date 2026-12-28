#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include <cub/cub.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/fast_divmod.cuh"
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
__host__ __device__ constexpr float kInfinity =
    std::numeric_limits<float>::infinity();

constexpr int kMaxReduceStridedDims = 8;

struct ReduceStrideMeta {
  int ndim = 0;
  int64_t dims[kMaxReduceStridedDims] = {};
  int64_t strides[kMaxReduceStridedDims] = {};
};

__device__ inline int64_t ComputeReduceOffset(int64_t flat_idx,
                                              const ReduceStrideMeta &meta) {
  int64_t offset = 0;
  int64_t rem = flat_idx;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.dims[d];
    rem /= meta.dims[d];
    offset += coord * meta.strides[d];
  }
  return offset;
}

ReduceStrideMeta BuildReduceMeta(const std::vector<int64_t> &dims,
                                 const std::vector<int64_t> &strides) {
  ReduceStrideMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = dims[i];
    meta.strides[i] = strides[i];
  }
  return meta;
}

std::vector<int64_t> ExtractNonReducedStrides(
    const std::shared_ptr<Tensor> &tensor, int64_t actual_dim, bool keep_dim) {
  const auto &strides = tensor->Strides();
  if (!keep_dim) {
    return strides;
  }
  std::vector<int64_t> out;
  out.reserve(strides.size() - 1);
  for (size_t d = 0; d < strides.size(); ++d) {
    if (static_cast<int64_t>(d) != actual_dim) {
      out.push_back(strides[d]);
    }
  }
  return out;
}

// Reduction operators
template <typename T, typename ReduceFunc>
struct CubOp;

template <typename T>
struct CubOp<T, CubSumOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(0); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Add<T>(a, b); }
  __device__ static CubSumOp Op() { return CubSumOp(); }
};

template <typename T>
struct CubOp<T, CubMaxOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(-kInfinity); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Max<T>(a, b); }
  __device__ static CubMaxOp Op() { return CubMaxOp(); }
};

template <typename T>
struct CubOp<T, CubMinOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(kInfinity); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Min<T>(a, b); }
  __device__ static CubMinOp Op() { return CubMinOp(); }
};

// Finalization strategies
template <typename T>
struct MeanFinalize {
  __device__ __forceinline__ T operator()(T sum, int64_t count) const {
    return common::cuda::Div(sum, common::cuda::Cast<T>(count));
  }
};

template <typename T>
struct IdentityFinalize {
  __device__ __forceinline__ T operator()(T val, int64_t) const { return val; }
};

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVector {
  T val[N];
};

template <typename T>
constexpr int kReduceVecSize = 16 / sizeof(T);

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16U) == 0U;
}

// Portable sub-warp reduction (works on both 32-wide CUDA and 64-wide MACA).
// Every lane in the physical warp must execute this without returning early.
template <int kWidth, typename ReduceFunc>
__device__ __forceinline__ float SubWarpReduce(float val) {
  static_assert(kWidth > 0 && kWidth <= 32 && (kWidth & (kWidth - 1)) == 0,
                "kWidth must be a power of two <= 32");
  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
#pragma unroll
  for (int offset = kWidth / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(full_mask, val, offset, kWidth);
    val = CubOp<float, ReduceFunc>::Reduce(val, other);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T CastReduceCount(int64_t H) {
  // TODO(lzm): directly use Cast<T> when (half and nv_bfloat16) <->
  // (integral types) is supported
  if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
    return common::cuda::Cast<T>(static_cast<float>(H));
  } else {
    return common::cuda::Cast<T>(H);
  }
}

// Sub-warp 128-bit vectorized inner-contiguous reduction (W == 1).
// Packs multiple output rows per 256-thread block with zero __syncthreads().
template <typename T, typename ReduceFunc, typename FinalizeOp, int VecSize,
          int kThreadsPerRow>
__global__ void ReduceInnerWarpVecKernel(const T *__restrict__ input,
                                         T *__restrict__ output, int64_t N,
                                         int64_t H, int64_t vec_H,
                                         FinalizeOp finalize_op) {
  using VecT = AlignedVector<T, VecSize>;
  constexpr int kBlockThreads = 256;
  constexpr int kRowsPerBlock = kBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  // Uniform loop across the block keeps all lanes converged for SubWarpReduce.
  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < N; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float acc = CubOp<float, ReduceFunc>::Init();
    if (row < N) {
      const VecT *row_ptr = reinterpret_cast<const VecT *>(input + row * H);
      for (int64_t v = lane_id; v < vec_H; v += kThreadsPerRow) {
        const VecT vals = row_ptr[v];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          acc = CubOp<float, ReduceFunc>::Reduce(
              acc, common::cuda::Cast<float>(vals.val[i]));
        }
      }
    }
    acc = SubWarpReduce<kThreadsPerRow, ReduceFunc>(acc);
    if (row < N && lane_id == 0) {
      output[row] = common::cuda::Cast<T>(finalize_op(acc, H));
    }
  }
}

// Block-wide 128-bit vectorized inner-contiguous reduction (W == 1) for large
// H, small N, or double inputs.
template <typename T, typename ReduceFunc, typename FinalizeOp, int VecSize,
          int BLOCK_SIZE>
__global__ void ReduceInnerBlockVecKernel(const T *__restrict__ input,
                                          T *__restrict__ output, int64_t N,
                                          int64_t H, int64_t vec_H,
                                          FinalizeOp finalize_op) {
  using VecT = AlignedVector<T, VecSize>;
  using AccT = std::conditional_t<std::is_same_v<T, double>, double, float>;
  using BlockReduce = cub::BlockReduce<AccT, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N;
       row += static_cast<int64_t>(gridDim.x)) {
    const VecT *row_ptr = reinterpret_cast<const VecT *>(input + row * H);
    AccT acc = CubOp<AccT, ReduceFunc>::Init();
    for (int64_t v = threadIdx.x; v < vec_H; v += BLOCK_SIZE) {
      const VecT vals = row_ptr[v];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        acc = CubOp<AccT, ReduceFunc>::Reduce(
            acc, common::cuda::Cast<AccT>(vals.val[i]));
      }
    }
    AccT reduced =
        BlockReduce(temp_storage).Reduce(acc, CubOp<AccT, ReduceFunc>::Op());
    if (threadIdx.x == 0) {
      output[row] = common::cuda::Cast<T>(finalize_op(reduced, H));
    }
    if (row + static_cast<int64_t>(gridDim.x) < N) {
      __syncthreads();
    }
  }
}

// 128-bit vectorized coalesced reduction for non-innermost / small-H using
// FastDivMod instead of 64-bit integer div/mod.
template <typename T, typename ReduceFunc, typename FinalizeOp, int VecSize>
__global__ void GenericReduceSmallHVecKernel(const T *__restrict__ input,
                                             T *__restrict__ output,
                                             uint32_t total_vecs, int64_t H,
                                             int64_t vec_W,
                                             common::cuda::FastDivMod vec_w_div,
                                             FinalizeOp finalize_op) {
  using VecT = AlignedVector<T, VecSize>;
  using AccT = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const VecT *in_vecs = reinterpret_cast<const VecT *>(input);
  VecT *out_vecs = reinterpret_cast<VecT *>(output);
  const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t idx =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_vecs; idx += grid_stride) {
    uint32_t n = 0;
    uint32_t vw = 0;
    common::cuda::DivMod(vec_w_div, static_cast<uint32_t>(idx), n, vw);
    const VecT *base = in_vecs + static_cast<int64_t>(n) * H * vec_W + vw;
    AccT acc[VecSize];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      acc[i] = CubOp<AccT, ReduceFunc>::Init();
    }
    for (int64_t h = 0; h < H; ++h) {
      const VecT vals = base[h * vec_W];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        acc[i] = CubOp<AccT, ReduceFunc>::Reduce(
            acc[i], common::cuda::Cast<AccT>(vals.val[i]));
      }
    }
    VecT out_vals;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_vals.val[i] = common::cuda::Cast<T>(finalize_op(acc[i], H));
    }
    out_vecs[idx] = out_vals;
  }
}

// Coalesced reduction kernel for non-innermost / small-H reductions where
// launching one 256-thread block per output element wastes warp occupancy.
template <typename T, typename ReduceFunc, typename FinalizeOp>
__global__ void GenericReduceSmallHKernel(const T *__restrict__ input,
                                          T *__restrict__ output, int64_t N,
                                          int64_t H, int64_t W,
                                          FinalizeOp finalize_op) {
  const int64_t total = N * W;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t n = idx / W;
    const int64_t w = idx % W;
    const T *base = input + n * H * W + w;
    T acc = CubOp<T, ReduceFunc>::Init();
    for (int64_t h = 0; h < H; ++h) {
      acc = CubOp<T, ReduceFunc>::Reduce(acc, base[h * W]);
    }
    output[idx] = finalize_op(acc, H);
  }
}

// Generic reduction kernel
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t N,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  int64_t idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  int64_t n = idx / W;
  int64_t w = idx % W;

  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int64_t input_idx = (n * H + h) * W + w;
    acc = CubOp<T, ReduceFunc>::Reduce(acc, input[input_idx]);
  }

  T reduced = BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(reduced, H);
  }
}

template <typename T, typename ReduceFunc, typename FinalizeOp>
__global__ void GenericReduceStridedSmallHKernel(const T *__restrict__ input,
                                                 T *__restrict__ output,
                                                 int64_t total, int64_t H,
                                                 ReduceStrideMeta in_meta,
                                                 int64_t h_stride,
                                                 FinalizeOp finalize_op) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t base = ComputeReduceOffset(idx, in_meta);
    T acc = CubOp<T, ReduceFunc>::Init();
    for (int64_t h = 0; h < H; ++h) {
      acc = CubOp<T, ReduceFunc>::Reduce(acc, input[base + h * h_stride]);
    }
    output[idx] = finalize_op(acc, H);
  }
}

template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceStridedKernel(const T *input, T *output,
                                           int64_t total, int64_t H,
                                           ReduceStrideMeta in_meta,
                                           int64_t h_stride,
                                           FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  for (int64_t idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const int64_t base = ComputeReduceOffset(idx, in_meta);
    T acc = CubOp<T, ReduceFunc>::Init();
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
      acc = CubOp<T, ReduceFunc>::Reduce(acc, input[base + h * h_stride]);
    }
    T reduced =
        BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());
    if (threadIdx.x == 0) {
      output[idx] = finalize_op(reduced, H);
    }
    __syncthreads();
  }
}

// 128-bit vectorized inner-contiguous backward for Sum/Mean (W == 1,
// !is_masked): computes the row gradient once in register per vector and writes
// once via 128-bit store using FastDivMod.
template <typename T, int VecSize>
__global__ void GenericReduceBackwardInnerVecKernel(
    T *__restrict__ grad_input, const T *__restrict__ grad_output,
    uint32_t total_vecs, int64_t H, common::cuda::FastDivMod vec_h_div,
    bool is_mean) {
  using VecT = AlignedVector<T, VecSize>;
  VecT *gi_vecs = reinterpret_cast<VecT *>(grad_input);
  const T h_casted = is_mean ? CastReduceCount<T>(H) : common::cuda::Cast<T>(1);
  const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t vid =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    uint32_t n = 0;
    uint32_t vh = 0;
    common::cuda::DivMod(vec_h_div, static_cast<uint32_t>(vid), n, vh);
    (void)vh;
    T val = grad_output[n];
    if (is_mean) {
      val = common::cuda::Div(val, h_casted);
    }
    VecT out_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_vec.val[i] = val;
    }
    gi_vecs[vid] = out_vec;
  }
}

// Unified backward kernel for Mean, Sum, Max, and Min
template <typename T>
__global__ void GenericReduceBackwardKernel(T *__restrict__ grad_input,
                                            const T *__restrict__ grad_output,
                                            const T *__restrict__ input,
                                            const T *__restrict__ reduced,
                                            int64_t N, int64_t H, int64_t W,
                                            bool is_mean, bool is_masked) {
  const int64_t total = N * H * W;
  const int64_t hw_size = H * W;
  const T h_casted = is_mean ? CastReduceCount<T>(H) : common::cuda::Cast<T>(1);
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t n = idx / hw_size;
    const int64_t w = (idx % hw_size) % W;
    const int64_t reduced_idx = n * W + w;

    if (is_masked) {
      const T selected = reduced[reduced_idx];
      const T value = input[idx];
      grad_input[idx] = (value == selected) ? grad_output[reduced_idx] : T(0);
    } else {
      T val = grad_output[reduced_idx];
      if (is_mean) {
        val = common::cuda::Div(val, h_casted);
      }
      grad_input[idx] = val;
    }
  }
}

template <typename T>
__global__ void GenericReduceStridedBackwardKernel(
    T *grad_input, const T *grad_output, const T *input, const T *reduced,
    int64_t N, int64_t H, int64_t W, ReduceStrideMeta go_meta,
    ReduceStrideMeta in_meta, int64_t in_h_stride, ReduceStrideMeta red_meta,
    bool is_mean, bool is_masked) {
  const int64_t total = N * H * W;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t n = idx / (H * W);
    const int64_t hw = idx % (H * W);
    const int64_t h = hw / W;
    const int64_t w = hw % W;
    const int64_t reduced_idx = n * W + w;

    const T go_val = grad_output[ComputeReduceOffset(reduced_idx, go_meta)];
    if (is_masked) {
      const T selected = reduced[ComputeReduceOffset(reduced_idx, red_meta)];
      const T value =
          input[ComputeReduceOffset(reduced_idx, in_meta) + h * in_h_stride];
      grad_input[idx] = (value == selected) ? go_val : T(0);
    } else if (is_mean) {
      T H_casted;
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
        H_casted = common::cuda::Cast<T>(static_cast<float>(H));
      } else {
        H_casted = common::cuda::Cast<T>(H);
      }
      grad_input[idx] = go_val / H_casted;
    } else {
      grad_input[idx] = go_val;
    }
  }
}
}  // namespace

// Common forward implementation for reduce ops
template <typename ReduceFunc, template <typename> class FinalizeOp>
std::shared_ptr<Tensor> ReduceOpForward(const std::shared_ptr<Tensor> &input,
                                        const int64_t dim,
                                        const bool keep_dim) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim =
      dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t total = N * W;
  if (total == 0) {
    return output;
  }

  constexpr int BLOCK_SIZE = 256;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto in_ref = input;
  if (!in_ref->IsContiguous()) {
    std::vector<int64_t> non_red_dims;
    std::vector<int64_t> non_red_strides;
    non_red_dims.reserve(input_dims.size() - 1);
    non_red_strides.reserve(input_dims.size() - 1);
    const auto &in_strides = in_ref->Strides();
    for (size_t d = 0; d < input_dims.size(); ++d) {
      if (static_cast<int64_t>(d) != actual_dim) {
        non_red_dims.push_back(input_dims[d]);
        non_red_strides.push_back(in_strides[d]);
      }
    }
    const auto coalesced = CoalesceDimensions(non_red_dims, {non_red_strides});
    if (coalesced.dims.size() <= static_cast<size_t>(kMaxReduceStridedDims)) {
      const ReduceStrideMeta in_meta =
          BuildReduceMeta(coalesced.dims, coalesced.strides_list[0]);
      const int64_t h_stride = in_strides[actual_dim];
      if (H <= 64) {
        const int num_blocks = static_cast<int>(
            std::min<int64_t>((total + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535));
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              GenericReduceStridedSmallHKernel<T, ReduceFunc, FinalizeOp<T>>
                  <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                      static_cast<const T *>(in_ref->DataPtr()),
                      static_cast<T *>(output->DataPtr()), total, H, in_meta,
                      h_stride, FinalizeOp<T>{});
            },
            "CUDA ReductionForward(strided)");
      } else {
        const int num_blocks =
            static_cast<int>(std::min<int64_t>(total, 65535));
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              GenericReduceStridedKernel<T, ReduceFunc, FinalizeOp<T>,
                                         BLOCK_SIZE>
                  <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                      static_cast<const T *>(in_ref->DataPtr()),
                      static_cast<T *>(output->DataPtr()), total, H, in_meta,
                      h_stride, FinalizeOp<T>{});
            },
            "CUDA ReductionForward(strided)");
      }
      return output;
    }
    in_ref = in_ref->EnsureContiguous("ReductionForward",
                                      FallbackReason::kUnsupportedRank);
  }

  if (W > 1 && H <= 64) {
    const int num_blocks_scalar = static_cast<int>(
        std::min<int64_t>((total + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535));
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr int VecSize = kReduceVecSize<T>;
          using AccT =
              std::conditional_t<std::is_same_v<T, double>, double, float>;
          const T *in_ptr = static_cast<const T *>(in_ref->DataPtr());
          T *out_ptr = static_cast<T *>(output->DataPtr());
          if (W % VecSize == 0 && IsAligned16(in_ptr) && IsAligned16(out_ptr)) {
            const int64_t vec_W = W / VecSize;
            const int64_t total_vecs = N * vec_W;
            if (vec_W > 0 &&
                total_vecs <= std::numeric_limits<uint32_t>::max()) {
              const int num_blocks = static_cast<int>(std::min<int64_t>(
                  (total_vecs + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535));
              GenericReduceSmallHVecKernel<T, ReduceFunc, FinalizeOp<AccT>,
                                           VecSize>
                  <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                      in_ptr, out_ptr, static_cast<uint32_t>(total_vecs), H,
                      vec_W,
                      common::cuda::MakeFastDivMod(
                          static_cast<uint32_t>(vec_W)),
                      FinalizeOp<AccT>{});
              return;
            }
          }
          GenericReduceSmallHKernel<T, ReduceFunc, FinalizeOp<T>>
              <<<num_blocks_scalar, BLOCK_SIZE, 0, cuda_stream>>>(
                  in_ptr, out_ptr, N, H, W, FinalizeOp<T>{});
        },
        "CUDA ReductionForward");
    return output;
  }

  if (W == 1 && H > 0) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr int VecSize = kReduceVecSize<T>;
          using AccT =
              std::conditional_t<std::is_same_v<T, double>, double, float>;
          const T *in_ptr = static_cast<const T *>(in_ref->DataPtr());
          T *out_ptr = static_cast<T *>(output->DataPtr());
          if (H % VecSize == 0 && IsAligned16(in_ptr)) {
            const int64_t vec_H = H / VecSize;
            if constexpr (!std::is_same_v<T, double>) {
              if (N >= 256 && vec_H <= 64) {
                constexpr int kThreadsPerRow = 16;
                constexpr int kRowsPerBlock = BLOCK_SIZE / kThreadsPerRow;
                const int num_blocks = static_cast<int>(std::min<int64_t>(
                    (N + kRowsPerBlock - 1) / kRowsPerBlock, 65535));
                ReduceInnerWarpVecKernel<T, ReduceFunc, FinalizeOp<float>,
                                         VecSize, kThreadsPerRow>
                    <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                        in_ptr, out_ptr, N, H, vec_H, FinalizeOp<float>{});
                return;
              }
              if (vec_H <= 1024 && (N >= 64 || vec_H <= 128)) {
                constexpr int kThreadsPerRow = 32;
                constexpr int kRowsPerBlock = BLOCK_SIZE / kThreadsPerRow;
                const int num_blocks = static_cast<int>(std::min<int64_t>(
                    (N + kRowsPerBlock - 1) / kRowsPerBlock, 65535));
                ReduceInnerWarpVecKernel<T, ReduceFunc, FinalizeOp<float>,
                                         VecSize, kThreadsPerRow>
                    <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                        in_ptr, out_ptr, N, H, vec_H, FinalizeOp<float>{});
                return;
              }
            }
            const int num_blocks =
                static_cast<int>(std::min<int64_t>(N, 65535));
            ReduceInnerBlockVecKernel<T, ReduceFunc, FinalizeOp<AccT>, VecSize,
                                      BLOCK_SIZE>
                <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                    in_ptr, out_ptr, N, H, vec_H, FinalizeOp<AccT>{});
            return;
          }
          GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
              <<<static_cast<int>(total), BLOCK_SIZE, 0, cuda_stream>>>(
                  in_ptr, out_ptr, N, H, W, FinalizeOp<T>{});
        },
        "CUDA ReductionForward");
    return output;
  }

  int threads_per_block = BLOCK_SIZE;
  int num_blocks = static_cast<int>(total);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(in_ref->DataPtr()),
                static_cast<T *>(output->DataPtr()), N, H, W, FinalizeOp<T>{});
      },
      "CUDA ReductionForward");
  return output;
}

// Common backward implementation for reduce ops
std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim, bool keep_dim,
    bool is_mean, bool is_masked) {
  int64_t actual_dim =
      dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t total = N * H * W;
  if (total == 0) {
    return grad_input;
  }

  int threads_per_block = 256;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto go_ref = grad_output;
  auto in_ref = input;
  auto red_ref = reduced;
  const bool all_contig = go_ref->IsContiguous() &&
                          (!in_ref || in_ref->IsContiguous()) &&
                          (!red_ref || red_ref->IsContiguous());

  if (!all_contig) {
    std::vector<int64_t> non_red_dims;
    non_red_dims.reserve(input_dims.size() - 1);
    for (size_t d = 0; d < input_dims.size(); ++d) {
      if (static_cast<int64_t>(d) != actual_dim) {
        non_red_dims.push_back(input_dims[d]);
      }
    }
    const auto go_non_red_strides =
        ExtractNonReducedStrides(go_ref, actual_dim, keep_dim);
    std::vector<std::vector<int64_t>> strides_list = {go_non_red_strides};
    int64_t in_h_stride = 0;
    if (is_masked) {
      std::vector<int64_t> in_non_red_strides;
      in_non_red_strides.reserve(input_dims.size() - 1);
      const auto &in_strides = in_ref->Strides();
      for (size_t d = 0; d < input_dims.size(); ++d) {
        if (static_cast<int64_t>(d) != actual_dim) {
          in_non_red_strides.push_back(in_strides[d]);
        }
      }
      in_h_stride = in_strides[actual_dim];
      strides_list.push_back(in_non_red_strides);
      strides_list.push_back(
          ExtractNonReducedStrides(red_ref, actual_dim, keep_dim));
    }
    const auto coalesced = CoalesceDimensions(non_red_dims, strides_list);
    if (coalesced.dims.size() <= static_cast<size_t>(kMaxReduceStridedDims)) {
      const ReduceStrideMeta go_meta =
          BuildReduceMeta(coalesced.dims, coalesced.strides_list[0]);
      ReduceStrideMeta in_meta;
      ReduceStrideMeta red_meta;
      if (is_masked) {
        in_meta = BuildReduceMeta(coalesced.dims, coalesced.strides_list[1]);
        red_meta = BuildReduceMeta(coalesced.dims, coalesced.strides_list[2]);
      }
      const int num_blocks = static_cast<int>(std::min<int64_t>(
          (total + threads_per_block - 1) / threads_per_block, 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            GenericReduceStridedBackwardKernel<T>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<const T *>(go_ref->DataPtr()),
                    in_ref ? static_cast<const T *>(in_ref->DataPtr())
                           : nullptr,
                    red_ref ? static_cast<const T *>(red_ref->DataPtr())
                            : nullptr,
                    N, H, W, go_meta, in_meta, in_h_stride, red_meta, is_mean,
                    is_masked);
          },
          "CUDA ReductionBackward(strided)");
      return grad_input;
    }
    go_ref = go_ref->EnsureContiguous("ReductionBackward",
                                      FallbackReason::kUnsupportedRank);
    if (in_ref) {
      in_ref = in_ref->EnsureContiguous("ReductionBackward",
                                        FallbackReason::kUnsupportedRank);
    }
    if (red_ref) {
      red_ref = red_ref->EnsureContiguous("ReductionBackward",
                                          FallbackReason::kUnsupportedRank);
    }
  }

  const int num_blocks = static_cast<int>(std::min<int64_t>(
      (total + threads_per_block - 1) / threads_per_block, 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        // The backward kernel assigns every grad_input element on all reduction
        // branches; no Fill is needed.
        T *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        const T *go_ptr = static_cast<const T *>(go_ref->DataPtr());
        if (W == 1 && !is_masked) {
          constexpr int VecSize = kReduceVecSize<T>;
          if (H % VecSize == 0 && IsAligned16(gi_ptr)) {
            const int64_t vec_H = H / VecSize;
            const int64_t total_vecs = N * vec_H;
            if (vec_H > 0 &&
                total_vecs <= std::numeric_limits<uint32_t>::max()) {
              const int vec_blocks = static_cast<int>(std::min<int64_t>(
                  (total_vecs + threads_per_block - 1) / threads_per_block,
                  65535));
              GenericReduceBackwardInnerVecKernel<T, VecSize>
                  <<<vec_blocks, threads_per_block, 0, cuda_stream>>>(
                      gi_ptr, go_ptr, static_cast<uint32_t>(total_vecs), H,
                      common::cuda::MakeFastDivMod(
                          static_cast<uint32_t>(vec_H)),
                      is_mean);
              return;
            }
          }
        }
        GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                      cuda_stream>>>(
            gi_ptr, go_ptr,
            in_ref ? static_cast<const T *>(in_ref->DataPtr()) : nullptr,
            red_ref ? static_cast<const T *>(red_ref->DataPtr()) : nullptr, N,
            H, W, is_mean, is_masked);
      },
      "CUDA ReductionBackward");
  return grad_input;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubSumOp, MeanFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubSumOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubMaxOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubMinOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::vector<int64_t> &input_dims,
                                     const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, nullptr, nullptr, input_dims, dim,
                          keep_dim, true, false);
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::vector<int64_t> &input_dims,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, nullptr, nullptr, input_dims, dim,
                          keep_dim, false, false);
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, input, reduced, input->Dims(), dim,
                          keep_dim, false, true);
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, input, reduced, input->Dims(), dim,
                          keep_dim, false, true);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_REDUCTION_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_REDUCTION_KERNEL(MeanForward)
REGISTER_CUDA_REDUCTION_KERNEL(SumForward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxForward)
REGISTER_CUDA_REDUCTION_KERNEL(MinForward)
REGISTER_CUDA_REDUCTION_KERNEL(MeanBackward)
REGISTER_CUDA_REDUCTION_KERNEL(SumBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CUDA_REDUCTION_KERNEL
