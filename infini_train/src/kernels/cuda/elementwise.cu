#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>

#include <cub/warp/warp_reduce.cuh>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;
constexpr int kLogicalWarpSize = 32;
static_assert(kLogicalWarpSize == 32,
              "BinaryBackwardKernel assumes a 32-lane logical warp");

// Aligned vector type for vectorized loads/stores (128-bit).
template <typename T, int N>
struct __align__(sizeof(T) * N) aligned_vector {
  T val[N];
};

// Elements per vectorized load/store: 128-bit / sizeof(T).
// float → 4, bf16/half → 8, double → 2.
template <typename T>
constexpr int kVecSize = 16 / sizeof(T);

// A has the output shape and B broadcasts to A. Keep one extent
// per run of equal broadcast behavior,
// innermost first. After singleton axes are skipped, at most 62 axes
// remain because NumElements validates a positive signed 64-bit product.
constexpr int kMaxBroadcastDims = 62;

struct BroadcastMeta {
  int64_t extents[kMaxBroadcastDims];
  int count;
  bool inner_broadcast;
  bool small_indices;
  // Reductions and output stores use logical indices. Only the reads
  // depend on each input's physical strides and storage offset.
  StridedLayout lhs, rhs, grad;
};

// Build a BroadcastMeta in a single pass without auxiliary vectors.
inline BroadcastMeta MakeBroadcastMeta(const std::vector<int64_t> &a_dims,
                                       const std::vector<int64_t> &b_dims,
                                       const std::vector<int64_t> &out_dims) {
  CHECK(a_dims == out_dims);
  CHECK(layout::IsOneWayBroadcastable(a_dims, b_dims));
  const auto n = layout::NumElements(a_dims);
  CHECK_GT(n, 0);
  BroadcastMeta meta{};
  meta.small_indices = n <= std::numeric_limits<uint32_t>::max();
  bool previous = false;
  for (size_t i = 0; i < a_dims.size(); ++i) {
    const int64_t extent = a_dims[a_dims.size() - 1 - i];
    if (extent == 1) {
      continue;
    }
    const bool broadcast =
        i >= b_dims.size() || b_dims[b_dims.size() - 1 - i] == 1;
    if (meta.count == 0 || broadcast != previous) {
      CHECK_LT(meta.count, kMaxBroadcastDims);
      if (meta.count == 0) {
        meta.inner_broadcast = broadcast;
      }
      meta.extents[meta.count++] = extent;
      previous = broadcast;
    } else {
      meta.extents[meta.count - 1] *= extent;
    }
  }
  return meta;
}

template <typename T, typename Func>
__global__ void UnaryForwardKernel(T *output, Func fn, size_t num_elements,
                                   size_t offset, const T *input,
                                   StridedLayout source) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = fn(input[source.Offset(idx)]);
  }
}

// Decode only B. Skip each broadcast run and concatenate the remaining
// coordinates in row-major order. The final run needs no division.
template <typename Index>
__device__ __forceinline__ Index RightOffset(Index index,
                                             const BroadcastMeta &meta) {
  Index offset = 0;
  Index stride = 1;
  bool broadcast = meta.inner_broadcast;
  for (int i = 0; i + 1 < meta.count; ++i) {
    const auto extent = static_cast<Index>(meta.extents[i]);
    if (!broadcast) {
      offset += (index % extent) * stride;
      stride *= extent;
    }
    index /= extent;
    broadcast = !broadcast;
  }
  return broadcast ? offset : offset + index * stride;
}

__device__ inline int64_t CalcOffset(int64_t index, const BroadcastMeta &meta) {
  return meta.small_indices ? RightOffset(static_cast<uint32_t>(index), meta)
                            : RightOffset(index, meta);
}

inline bool ShapesEqual(const std::vector<int64_t> &a,
                        const std::vector<int64_t> &b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

template <typename T, typename Func>
__global__ void BinaryForwardKernel(T *output, Func fn, BroadcastMeta meta,
                                    const T *a, const T *b,
                                    size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }

  output[idx] =
      fn(a[meta.lhs.Offset(idx)], b[meta.rhs.Offset(CalcOffset(idx, meta))]);
}

// Fast path: no broadcast, contiguous tensors — skip CalcOffset entirely
template <typename T, typename Func, typename Right>
__global__ void BinaryForwardKernelNoBroadcast(T *__restrict__ output, Func fn,
                                               const T *__restrict__ a,
                                               const Right *__restrict__ b,
                                               size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(a[idx], b[idx]);
  }
}

// Fast path backward: no broadcast, contiguous — skip CalcOffset entirely
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastFast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

// Vectorized fast path backward: no broadcast, contiguous.
// Each thread processes VecSize elements using 128-bit loads/stores.
template <typename T, int VecSize, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastVectorized(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;

    // 128-bit vectorized loads
    VecT g_vec = *reinterpret_cast<const VecT *>(&grad_out[base]);
    VecT a_vec, b_vec;
    if (inA) {
      a_vec = *reinterpret_cast<const VecT *>(&inA[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        a_vec.val[i] = T(0);
      }
    }
    if (inB) {
      b_vec = *reinterpret_cast<const VecT *>(&inB[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        b_vec.val[i] = T(0);
      }
    }

    // Element-wise computation
    VecT outA_vec, outB_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      outA_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_vec.val[i]));
      outB_vec.val[i] = Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_vec.val[i]));
    }

    // 128-bit vectorized stores
    *reinterpret_cast<VecT *>(&outA[base]) = outA_vec;
    *reinterpret_cast<VecT *>(&outB[base]) = outB_vec;
  }

  // Handle tail elements (numel % VecSize != 0)
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

inline dim3 ChooseBlockDims(size_t num_elements) {
  return dim3(ChooseBlockSize(num_elements));
}

// launch the given kernel function with the given output and inputs
template <typename T, typename Kernel, typename... Inputs>
void LaunchKernel(Kernel &&kernel, const std::shared_ptr<Tensor> &output,
                  const Inputs &...inputs) {
  auto extract_ptrs = [](const auto &...ts) {
    return std::make_tuple(static_cast<T *>(ts ? ts->DataPtr() : nullptr)...);
  };
  auto input_ptrs = extract_ptrs(inputs...);

  const size_t num_elements = output->NumElements();
  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = static_cast<size_t>(grid_dims.x) * block_dims.x;

  for (size_t offset = 0; offset < num_elements; offset += step) {
    std::apply(
        [&](auto... ptrs) { kernel(grid_dims, block_dims, offset, ptrs...); },
        input_ptrs);
  }
}

// launch a forward elementwise operation given the calculation function,
// output, and the inputs Note: currently only support unary and binary
// operations
template <typename T, typename Func, typename... Inputs>
void LaunchForward(Func func, const std::shared_ptr<Tensor> &output,
                   const Inputs &...inputs) {
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  T *output_ptr = static_cast<T *>(output->DataPtr());

  if constexpr (sizeof...(inputs) == 1) {
    // Unary case
    LaunchKernel<T>(
        [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
          UnaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
              output_ptr, func, output->NumElements(), offset, ptrs...,
              DescribeLayout(inputs)...);
        },
        output, inputs...);
  } else if constexpr (sizeof...(inputs) == 2) {
    // Binary case
    auto input_tuple = std::make_tuple(inputs...);
    const auto &input_a = std::get<0>(input_tuple);
    const auto &input_b = std::get<1>(input_tuple);

    const auto &a_dims = input_a->Dims();
    const auto &b_dims = input_b->Dims();
    const auto &out_dims = output->Dims();

    // Keep the aligned dense path free of view indexing.
    if (ShapesEqual(a_dims, out_dims) && ShapesEqual(b_dims, out_dims) &&
        input_a->IsContiguous() && input_b->IsContiguous()) {
      const size_t num_elements = output->NumElements();
      const T *a_ptr = static_cast<const T *>(input_a->DataPtr());
      const T *b_ptr = static_cast<const T *>(input_b->DataPtr());
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryForwardKernelNoBroadcast<<<grid_dims, block_dims, 0, cuda_stream>>>(
          output_ptr, func, a_ptr, b_ptr, num_elements);
    } else {
      // Broadcast path: pass strides/shapes by value via kernel parameter
      // memory. This avoids the per-call
      // cudaMallocAsync/cudaMemcpyAsync/cudaFreeAsync that previously dominated
      // the host-side jitter floor (especially under LoRA training).
      BroadcastMeta meta = MakeBroadcastMeta(a_dims, b_dims, out_dims);
      meta.lhs = DescribeLayout(input_a);
      meta.rhs = DescribeLayout(input_b);

      LaunchKernel<T>(
          [&](dim3 grid, dim3 block, size_t /*offset*/, const T *a_ptr,
              const T *b_ptr) {
            BinaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, meta, a_ptr, b_ptr, output->NumElements());
          },
          output, inputs...);
    }
  } else {
    static_assert(
        sizeof...(inputs) == 1 || sizeof...(inputs) == 2,
        "LaunchForward currently only supports unary and binary operations.");
  }
}

// Backward kernel for unary operators
template <typename T, typename Func>
__global__ void UnaryBackwardKernel(T *output, Func fn, size_t num_elements,
                                    size_t offset, const T *grad_output,
                                    const T *input, StridedLayout grad_layout,
                                    StridedLayout source) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = Mul<T>(grad_output[grad_layout.Offset(idx)],
                         fn(input ? input[source.Offset(idx)] : T(0)));
  }
}

// Each B element is used exactly once, so gradients can be written directly
// without reduction.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[meta.lhs.Offset(idx)] : T(0);
    const T b = inB ? inB[meta.rhs.Offset(idx)] : T(0);
    const T dy = grad_out[meta.grad.Offset(idx)];
    outA[idx] = Mul<T>(dy, fn_a(a, b));
    outB[idx] = Mul<T>(dy, fn_b(a, b));
  }
}

// First pass of histogram two-pass strategy: per-block accumulation in shared
// memory.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardBhistPass1Kernel(
    T *__restrict__ outA, float *__restrict__ work, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, int K, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  extern __shared__ float s_hist[];  // dynamic shared memory: K bins plus
                                     // padding for every 32 buckets
  const int pad = K >> 5;  // insert one padding slot for every 32 buckets
  const int hist_len = K + pad;

  // Zero the shared histogram buffer.
  for (int t = threadIdx.x; t < hist_len; t += blockDim.x) {
    s_hist[t] = 0.0f;
  }
  __syncthreads();

  const size_t total_threads = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += total_threads) {
    // Linearized offset for B under general broadcasting.
    const int64_t b_off = CalcOffset(idx, meta);
    const int bin = static_cast<int>(b_off);  // assume K fits in a 32-bit int
    const int pbin = bin + (bin >> 5);        // apply padding mapping

    const int64_t a_off = idx;

    const T a = inA ? inA[meta.lhs.Offset(a_off)] : T(0);
    const T b = inB ? inB[meta.rhs.Offset(bin)] : T(0);
    const T dy = grad_out[meta.grad.Offset(idx)];

    // A is not broadcast, so gradients can be written directly.
    outA[a_off] = Mul<T>(dy, fn_a(a, b));

    // Accumulate B's contribution into the shared histogram using float
    // precision.
    const float g = common::cuda::Cast<float>(Mul<T>(dy, fn_b(a, b)));
    atomicAdd(&s_hist[pbin], g);
  }
  __syncthreads();

  // Write this block's histogram back to the global workspace: work[block, :].
  float *dst = work + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(K);
  for (int bin = threadIdx.x; bin < K; bin += blockDim.x) {
    const int pbin = bin + (bin >> 5);
    dst[bin] = s_hist[pbin];
  }
}

// Second pass for histogram path: tile the workspace along CTA dimension and
// atomically add into float buffer.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce2D(const float *__restrict__ work,
                                                 float *__restrict__ outB_accum,
                                                 size_t numBlocks, int K,
                                                 int tile_height) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) {
    return;
  }

  const size_t begin_row =
      static_cast<size_t>(blockIdx.y) * static_cast<size_t>(tile_height);
  const size_t end_row =
      min(begin_row + static_cast<size_t>(tile_height), numBlocks);

  float acc = 0.0f;
  for (size_t row = begin_row; row < end_row; ++row) {
    acc += work[row * static_cast<size_t>(K) + k];
  }

  atomicAdd(outB_accum + k, acc);
}

// Convert the accumulated float buffer back to the target type
// (bf16/half/float).
template <typename T>
__global__ void CastFloatToTBhist(const float *__restrict__ src,
                                  T *__restrict__ dst, int K) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < K) {
    dst[k] = common::cuda::Cast<T>(src[k]);
  }
}

// Legacy single-dimensional reduction fallback for small grids where atomic
// tiling is unnecessary.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce1D(const float *__restrict__ work,
                                                 T *__restrict__ outB,
                                                 size_t numBlocks, int K) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= static_cast<size_t>(K)) {
    return;
  }

  float acc = 0.0f;
  for (size_t b = 0; b < numBlocks; ++b) {
    acc += work[b * static_cast<size_t>(K) + k];
  }
  outB[k] = common::cuda::Cast<T>(acc);
}

// Helper that materializes the two-pass histogram path for bf16/half B
// gradients.
template <typename T, typename FuncA, typename FuncB>
void BinaryBackwardBhistLaunch(FuncA fn_a, FuncB fn_b, T *outA, T *outB,
                               const T *grad_out, const BroadcastMeta &meta,
                               size_t numel, int K, const T *inA, const T *inB,
                               cudaStream_t stream) {
  const int kBlockSize = 256;
  int grid = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  if (grid < 1) {
    grid = 1;
  }

  // Workspace layout: [grid, K] floats.
  float *work = nullptr;
  CUDA_CHECK(cudaMallocAsync(
      &work, static_cast<size_t>(grid) * static_cast<size_t>(K) * sizeof(float),
      stream));

  // Pass 1: per-block histogram accumulation.
  const size_t smem_bytes = static_cast<size_t>(K + (K >> 5)) * sizeof(float);
  BinaryBackwardBhistPass1Kernel<T, FuncA, FuncB>
      <<<grid, kBlockSize, smem_bytes, stream>>>(outA, work, fn_a, fn_b, meta,
                                                 numel, K, grad_out, inA, inB);
  CUDA_CHECK(cudaGetLastError());

  // Pass 2: choose between 1D and 2D reductions depending on workload shape.
  int dev = 0;
  int sm_count = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));

  const int RED_THREADS = 256;
  const int oneD_blocks = (K + RED_THREADS - 1) / RED_THREADS;

  // Use the 2D path when the 1D kernel underutilizes the SMs and there are many
  // partial histograms to merge.
  const bool use2D = (oneD_blocks < sm_count) && (grid > 4 * sm_count);

  if (!use2D) {
    // Fallback: reuse the legacy 1D kernel without atomics.
    const dim3 rgrid(oneD_blocks);
    const dim3 rblock(RED_THREADS);
    BinaryBackwardBhistPass2Reduce1D<T><<<rgrid, rblock, 0, stream>>>(
        work, outB, static_cast<size_t>(grid), K);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // 2D tiling path: slice the workspace and accumulate using float atomics.
    constexpr int kTileHeight =
        128;  // rows per CTA; tune between 128 and 256 if needed
    float *outB_accum = nullptr;
    CUDA_CHECK(cudaMallocAsync(&outB_accum,
                               static_cast<size_t>(K) * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(outB_accum, 0,
                               static_cast<size_t>(K) * sizeof(float), stream));

    const dim3 rblock(RED_THREADS, 1, 1);
    const dim3 rgrid2((K + RED_THREADS - 1) / RED_THREADS,
                      (grid + kTileHeight - 1) / kTileHeight, 1);

    BinaryBackwardBhistPass2Reduce2D<T><<<rgrid2, rblock, 0, stream>>>(
        work, outB_accum, static_cast<size_t>(grid), K, kTileHeight);
    CUDA_CHECK(cudaGetLastError());

    // Convert accumulated floats back to the target dtype.
    const dim3 cgrid((K + RED_THREADS - 1) / RED_THREADS);
    CastFloatToTBhist<T>
        <<<cgrid, RED_THREADS, 0, stream>>>(outB_accum, outB, K);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(outB_accum, stream));
  }

  CUDA_CHECK(cudaFreeAsync(work, stream));
}

// Backward kernel for binary operators
// TODO(lzm): determining and passing b_is_broadcasted from the caller; optimize
// further
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, const T *grad_output,
                                     const T *input_a, const T *input_b) {
  extern __shared__ char shared_memory[];
  const int tid = threadIdx.x;
  const int lane_id = tid % kLogicalWarpSize;
  const int logical_warp_id = tid / kLogicalWarpSize;

  using WarpReduce = cub::WarpReduce<float, kLogicalWarpSize>;
  auto *temp_storage =
      reinterpret_cast<typename WarpReduce::TempStorage *>(shared_memory);

  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
  bool in_bounds = (idx < num_elements);

  int64_t a_offset = 0, b_offset = 0;
  T a_val = T(0), b_val = T(0);
  float grad_val = 0.0f;

  if (in_bounds) {
    a_offset = idx;
    b_offset = CalcOffset(idx, meta);
    a_val = input_a ? input_a[meta.lhs.Offset(a_offset)] : T(0);
    b_val = input_b ? input_b[meta.rhs.Offset(b_offset)] : T(0);
    const T dy = grad_output[meta.grad.Offset(idx)];
    output_a[a_offset] = Mul<T>(dy, fn_a(a_val, b_val));
    grad_val = common::cuda::Cast<float>(Mul<T>(dy, fn_b(a_val, b_val)));
  }

  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
  const WarpMask physical_active_mask = __ballot_sync(full_mask, in_bounds);
  const int physical_lane = tid % warpSize;
  const int logical_base =
      (physical_lane / kLogicalWarpSize) * kLogicalWarpSize;
  const WarpMask logical_lane_mask =
      static_cast<WarpMask>(uint64_t{0xffffffff} << logical_base);
  const WarpMask active_mask = physical_active_mask & logical_lane_mask;
  if (active_mask == 0) {
    return;
  }

  const unsigned logical_active_mask =
      static_cast<unsigned>(static_cast<uint64_t>(active_mask) >> logical_base);
  const int leader = __ffs(logical_active_mask) - 1;
  // All lanes in a nonempty logical warp participate, including out-of-bounds
  // lanes with zero gradients. Use the active mask only to select valid offsets
  // so warp_uniform agrees across all lanes before Sum.
  const int64_t common_offset =
      __shfl_sync(logical_lane_mask, b_offset, leader, kLogicalWarpSize);

  bool warp_uniform = true;
  for (int i = 0; i < kLogicalWarpSize; ++i) {
    if (!(logical_active_mask & (unsigned{1} << i))) {
      continue;
    }
    const int64_t offset_i =
        __shfl_sync(logical_lane_mask, b_offset, i, kLogicalWarpSize);
    if (offset_i != common_offset) {
      warp_uniform = false;
      break;
    }
  }

  if (warp_uniform) {
    const float reduced =
        WarpReduce(temp_storage[logical_warp_id]).Sum(grad_val);
    if (lane_id == leader) {
      // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to
      // float, needs further optimization
      atomicAdd(&output_b[common_offset], common::cuda::Cast<T>(reduced));
    }
  } else if (in_bounds) {
    // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to float,
    // needs further optimization
    atomicAdd(&output_b[b_offset], common::cuda::Cast<T>(grad_val));
  }
}

// NOTE(dcj): Specialized BinaryBackwardKernel for low-precision types (__half /
// bfloat16)
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, size_t b_num_elements,
                                     const T *grad_output, const T *input_a,
                                     const T *input_b, bool fast_atomics) {
  const int tid = threadIdx.x;
  const int block_threads = blockDim.x;
  const bool distinct =
      meta.count && !meta.inner_broadcast && meta.extents[0] >= block_threads;
  size_t global_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
  // Spread coalesced warps over outer rows when many consecutive blocks
  // would contend for the same B row and no local reduction is needed.
  if (distinct && meta.count > 2 && block_threads % kLogicalWarpSize == 0) {
    const size_t warp =
        static_cast<size_t>(tid / kLogicalWarpSize) * gridDim.x + blockIdx.x;
    global_idx = warp * kLogicalWarpSize + tid % kLogicalWarpSize;
  }
  bool in_bounds = (global_idx < num_elements);

  // Dynamic shared memory layout: split offsets and gradients into parallel
  // arrays.
  extern __shared__ char shared_memory[];
  int64_t *s_offset = reinterpret_cast<int64_t *>(shared_memory);
  float *s_grad = reinterpret_cast<float *>(s_offset + block_threads +
                                            block_threads / kLogicalWarpSize);

  // Padding: insert one slot per 32 threads to avoid bank conflicts.
  const int padded_tid = tid + (tid >> 5);

  // Each thread calculates its own a_offset and b_offset
  int64_t a_offset = 0, b_offset = 0;
  float grad_val = 0.0f;
  T a_val = T(0), b_val = T(0);

  if (in_bounds) {
    a_offset = global_idx;
    b_offset = CalcOffset(global_idx, meta);

    a_val = input_a ? input_a[meta.lhs.Offset(a_offset)] : T(0);
    b_val = input_b ? input_b[meta.rhs.Offset(b_offset)] : T(0);
    const T dy = grad_output[meta.grad.Offset(global_idx)];

    // Compute gradient contribution for output_a
    output_a[a_offset] = Mul<T>(dy, fn_a(a_val, b_val));
    // Store gradient contribution for output_b in float for accumulation
    grad_val = common::cuda::Cast<float>(Mul<T>(dy, fn_b(a_val, b_val)));
  }

  // For the original contiguous block, all trailing coordinates
  // of B were distinct. Keep the same per-element atomic additions.
  if (distinct) {
    if (in_bounds) {
      fastAtomicAdd<T, size_t>(output_b, b_offset, b_num_elements,
                               common::cuda::Cast<T>(grad_val), fast_atomics);
    }
    return;
  }

  // Store partial results in shared memory.
  s_offset[padded_tid] = in_bounds ? b_offset : -1;
  s_grad[padded_tid] = grad_val;

  __syncthreads();

  // Perform block-wide reduction with padded indices.
  for (int stride = 1; stride < block_threads; stride *= 2) {
    __syncthreads();
    if ((tid % (2 * stride)) == 0 && (tid + stride) < block_threads) {
      const int p1 = tid + (tid >> 5);
      const int p2 = (tid + stride) + ((tid + stride) >> 5);

      if (s_offset[p1] == s_offset[p2] && s_offset[p1] != -1) {
        s_grad[p1] += s_grad[p2];
        s_offset[p2] = -1;
      }
    }
  }
  __syncthreads();

  // Write final result back to global memory
  if (in_bounds) {
    const int shared_idx = tid + (tid >> 5);
    if (s_offset[shared_idx] != -1) {
      fastAtomicAdd<T, size_t>(output_b, s_offset[shared_idx], b_num_elements,
                               common::cuda::Cast<T>(s_grad[shared_idx]),
                               fast_atomics);
    }
  }
}

// launch unary operator's backward kernel
template <typename T, typename Func, typename... Inputs>
void LaunchBackward(Func func, const std::shared_ptr<Tensor> &output,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  T *output_ptr = static_cast<T *>(output->DataPtr());
  const T *grad_ptr = static_cast<const T *>(grad_output->DataPtr());

  LaunchKernel<T>(
      [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
        UnaryBackwardKernel<<<grid, block, 0, cuda_stream>>>(
            output_ptr, func, output->NumElements(), offset, grad_ptr, ptrs...,
            DescribeLayout(grad_output), DescribeLayout(inputs)...);
      },
      output, inputs...);
}

// launch binary operator's backward kernel
template <typename T, typename FuncA, typename FuncB, typename... Inputs>
void LaunchBackward(FuncA fun_a, FuncB fun_b,
                    const std::shared_ptr<Tensor> &output_a,
                    const std::shared_ptr<Tensor> &output_b,
                    const std::vector<int64_t> &a_dims,
                    const std::vector<int64_t> &b_dims,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  auto device = output_a->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  T *output_a_ptr = static_cast<T *>(output_a->DataPtr());
  T *output_b_ptr = static_cast<T *>(output_b->DataPtr());
  const T *grad_output_ptr = static_cast<const T *>(grad_output->DataPtr());

  const auto &out_dims = grad_output->Dims();
  const size_t num_elements = grad_output->NumElements();

  // Fast path: no broadcast, contiguous — skip cudaMalloc/Memcpy/CalcOffset.
  if (ShapesEqual(a_dims, b_dims) && ShapesEqual(a_dims, out_dims) &&
      grad_output->IsContiguous() &&
      ((!inputs || inputs->IsContiguous()) && ...)) {
    auto extract_ptrs = [](const auto &...ts) {
      return std::make_tuple(
          static_cast<const T *>(ts ? ts->DataPtr() : nullptr)...);
    };
    auto [input_a_ptr, input_b_ptr] = extract_ptrs(inputs...);

    constexpr int VecSize = kVecSize<T>;
    // Use vectorized kernel if all pointers are 16-byte aligned and numel is
    // large enough
    const bool can_vectorize =
        (num_elements >= static_cast<size_t>(VecSize)) &&
        (reinterpret_cast<uintptr_t>(output_a_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(output_b_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(grad_output_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (!input_a_ptr ||
         reinterpret_cast<uintptr_t>(input_a_ptr) % (sizeof(T) * VecSize) ==
             0) &&
        (!input_b_ptr ||
         reinterpret_cast<uintptr_t>(input_b_ptr) % (sizeof(T) * VecSize) == 0);

    if (can_vectorize) {
      const size_t num_vecs = num_elements / VecSize;
      dim3 block_dims(std::min(static_cast<size_t>(256),
                               std::min(num_vecs, static_cast<size_t>(1024))));
      dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastVectorized<T, VecSize>
          <<<grid_dims, block_dims, 0, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements,
              grad_output_ptr, input_a_ptr, input_b_ptr);
    } else {
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastFast<<<grid_dims, block_dims, 0, stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements,
          grad_output_ptr, input_a_ptr, input_b_ptr);
    }
    return;
  }

  // Broadcast path: pass compact indexing runs via kernel parameter memory.
  // This avoids the per-call cudaMallocAsync/cudaMemcpyAsync/cudaFreeAsync that
  // previously dominated the host-side jitter floor (especially under LoRA
  // training).
  BroadcastMeta meta = MakeBroadcastMeta(a_dims, b_dims, out_dims);
  const auto saved = std::tie(inputs...);
  meta.lhs = DescribeLayout(std::get<0>(saved));
  meta.rhs = DescribeLayout(std::get<1>(saved));
  meta.grad = DescribeLayout(grad_output);
  const auto b_num_elements = output_b->NumElements();

  // Equal logical counts imply a one-to-one mapping for a valid broadcast.
  // The two outputs then need stores, never atomics on uninitialized data.
  if (b_num_elements == num_elements) {
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          BinaryBackwardKernelNoBroadcast<T, FuncA, FuncB>
              <<<grid, block, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                           fun_b, meta, num_elements,
                                           grad_output_ptr, ptrs...);
        },
        output_a, inputs...);
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          const int block_threads = static_cast<int>(block.x);
          const int num_warps = CEIL_DIV(block_threads, kLogicalWarpSize);
          const size_t smem_size =
              num_warps *
              sizeof(cub::WarpReduce<float, kLogicalWarpSize>::TempStorage);
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              grad_output_ptr, ptrs...);
        },
        output_a, inputs...);
  } else if constexpr (std::is_same_v<T, __half> ||
                       std::is_same_v<T, __nv_bfloat16>) {
    if (!b_dims.empty() && b_dims.back() > 1 && b_num_elements <= 4096) {
      // Small K with variation in the innermost dimension: use two-pass
      // histogram strategy.
      LaunchKernel<T>(
          [=](dim3 /*grid*/, dim3 /*block*/, size_t /*offset*/,
              const T *input_a_ptr, const T *input_b_ptr) {
            BinaryBackwardBhistLaunch<T, FuncA, FuncB>(
                fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr, meta,
                num_elements, static_cast<int>(b_num_elements), input_a_ptr,
                input_b_ptr, stream);
          },
          output_a, inputs...);

      return;
    }

    // Otherwise fall back to the block-reduction kernel with SoA layout and
    // fast atomics.
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          const int block_threads = static_cast<int>(block.x);
          const int padded_block =
              block_threads + block_threads / kLogicalWarpSize;
          const size_t smem_size = static_cast<size_t>(padded_block) *
                                   (sizeof(int64_t) + sizeof(float));
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              output_b->NumElements(), grad_output_ptr, ptrs...,
              /*fast_atomics=*/true);
        },
        output_a, inputs...);
  }
}

template <typename Func>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     Func unary_fn) {
  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());

  switch (dtype) {
    DISPATCH_CASE(WRAP(LaunchForward<float>(unary_fn, output, input);),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(unary_fn, output, input);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(unary_fn, output, input);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, Func unary_fn) {
  CHECK(!a || a->NumElements() == grad_output->NumElements());
  auto dtype = grad_output->Dtype();
  auto a_dtype = a ? a->Dtype() : dtype;
  DataType promoted_type = PromoteDataTypes(dtype, a_dtype);

  auto grad_output_promoted =
      dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto output = std::make_shared<Tensor>(grad_output->Dims(), promoted_type,
                                         grad_output->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    LaunchBackward<float>(unary_fn, output,
                                          grad_output_promoted, a_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<nv_bfloat16>(
                        unary_fn, output, grad_output_promoted, a_promoted);
                  }),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<int64_t>(unary_fn, output,
                                            grad_output_promoted, a_promoted);
                  }),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary backward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b,
                                      Func binary_fn) {
  auto a_dtype = a->Dtype();
  auto b_dtype = b->Dtype();

  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = b_dtype == promoted_type
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default
  CHECK(a->NumElements() >= b->NumElements() &&
        a->NumElements() % b->NumElements() == 0);

  auto output =
      std::make_shared<Tensor>(a->Dims(), promoted_type, a->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(
        WRAP(LaunchForward<float>(binary_fn, output, a_promoted, b_promoted);),
        DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(binary_fn, output, a_promoted,
                                                  b_promoted);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(binary_fn, output, a_promoted,
                                              b_promoted);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename FuncA, typename FuncB>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    FuncA fn_a, FuncB fn_b) {
  const auto a_num_elements = layout::NumElements(a_dims);
  const auto b_num_elements = layout::NumElements(b_dims);

  std::shared_ptr<Tensor> a_promoted = a;
  std::shared_ptr<Tensor> b_promoted = b;
  std::shared_ptr<Tensor> grad_output_promoted = grad_output;

  auto dtype = grad_output_promoted->Dtype();
  auto device = grad_output->GetDevice();

  auto a_dtype = a_promoted ? a_promoted->Dtype() : dtype;
  auto b_dtype = b_promoted ? b_promoted->Dtype() : dtype;
  // Compute dtype determined by saved tensors (forward compute dtype), not
  // grad_output
  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  CHECK(a_num_elements >= b_num_elements &&
        a_num_elements % b_num_elements == 0);

  auto promote_if_needed = [&](std::shared_ptr<Tensor> &t,
                               size_t expected_numel, DataType promoted_type) {
    if (t) {
      CHECK(expected_numel == t->NumElements());
      if (t->Dtype() != promoted_type) {
        t = std::make_shared<Tensor>(t->To(promoted_type));
      }
    }
  };
  promote_if_needed(a_promoted, a_num_elements, promoted_type);
  promote_if_needed(b_promoted, b_num_elements, promoted_type);
  if (dtype != promoted_type) {
    grad_output_promoted =
        std::make_shared<Tensor>(grad_output_promoted->To(promoted_type));
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);

  // Every path stores dA directly when A already has the output shape.
  // A broadcast dB still needs its initial zero for atomic accumulation.
  const bool full_a = ShapesEqual(a_dims, grad_output->Dims());
  if (!full_a) {
    grad_a->Fill(0.0f);
  }
  if (!full_a || !ShapesEqual(a_dims, b_dims)) {
    grad_b->Fill(0.0f);
  }

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    LaunchBackward<float>(fn_a, fn_b, grad_a, grad_b, a_dims,
                                          b_dims, grad_output_promoted,
                                          a_promoted, b_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<nv_bfloat16>(
                        fn_a, fn_b, grad_a, grad_b, a_dims, b_dims,
                        grad_output_promoted, a_promoted, b_promoted);
                  }),
                  DataType::kBFLOAT16)
      // FIXME(zbl): AtomicAdd does not support int64_t
      // DISPATCH_CASE(WRAP({
      //                   grad_a->Fill(0.0);
      //                   grad_b->Fill(0.0);
      //                   LaunchBackward<int64_t>(fn_a, fn_b, grad_a, grad_b,
      //                   a_dims, b_dims, grad_output, a, b);
      //               }),
      //               DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary backward: 'Unsupported data type'");
  }

  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Neg(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, nullptr,
                                                      [] __device__(auto x) {
                                                        return decltype(x){-1};
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input,
                               [] __device__(auto x) { return Reciprocal(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Div(decltype(x){-1}, Mul(x, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Sin(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Neg(Sin(x)); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Tanh(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, output,
               [] __device__(auto x) { return decltype(x){1} - Mul(x, x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  DISPATCH(input->Dtype(), WRAP({
             if (scalar_is_base) {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(static_cast<decltype(x)>(scalar), x);
               });
             } else {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(x, static_cast<decltype(x)>(scalar));
               });
             }
           }),
           INFINI_ALL_FLOATING_TYPES);
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, input,
               [scalar, scalar_is_base] __device__(auto x) {
                 auto casted_scalar = common::cuda::Cast<decltype(x)>(scalar);
                 if (scalar_is_base) {
                   return Mul(Log(casted_scalar), Pow(casted_scalar, x));
                 } else {
                   return Mul(casted_scalar,
                              Pow(x, casted_scalar - decltype(x){1}));
                 }
               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Rsqrt(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Mul(static_cast<decltype(x)>(-0.5),
                                             Mul(Reciprocal(x), Rsqrt(x)));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Exp(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto y) { return y; });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Log(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, input,
                                                      [] __device__(auto x) {
                                                        return Reciprocal(x);
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x == y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return x == static_cast<decltype(x)>(scalar)
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x < y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x < static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x <= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x <= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x > y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x > static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x >= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x >= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} ||
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} &&
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

namespace {
size_t BroadcastRowWidth(const std::vector<int64_t> &a,
                         const std::vector<int64_t> &b) {
  // Ignore leading singleton dimensions, but never an interior singleton.
  if (b.size() > a.size()) {
    return 0;
  }
  size_t width = 1;
  for (size_t i = 0; i < b.size(); ++i) {
    if (width == 1 && b[i] == 1) {
      continue;
    }
    if (b[i] != a[a.size() - b.size() + i] || b[i] <= 0) {
      return 0;
    }
    width *= b[i];
  }
  return width;
}

// Promote each BF16 element in registers before adding the FP32 suffix.
__global__ void AddForwardRowsKernel(const nv_bfloat16 *__restrict__ input,
                                     const float *__restrict__ bias,
                                     float *__restrict__ output, size_t rows,
                                     size_t width) {
  for (size_t col = blockIdx.x * blockDim.x + threadIdx.x; col < width;
       col += blockDim.x * gridDim.x) {
    const float value = bias[col];
    for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
      const size_t i = row * width + col;
      output[i] = Add(__bfloat162float(input[i]), value);
    }
  }
}
}  // namespace

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (IsStridedViewMode() && a->Dtype() != b->Dtype() && a->IsContiguous() &&
      b->IsContiguous() && a->NumElements() != 0) {
    const bool swap = a->Dtype() == DataType::kBFLOAT16;
    const auto &x = swap ? b : a;
    const auto &y = swap ? a : b;
    const bool same = a->Dims() == b->Dims();
    const size_t width =
        !same && swap ? BroadcastRowWidth(a->Dims(), b->Dims()) : 0;
    if ((same || width >= 32) && x->Dtype() == DataType::kFLOAT32 &&
        y->Dtype() == DataType::kBFLOAT16) {
      const auto device = a->GetDevice();
      auto out =
          std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32, device);
      const auto stream =
          dynamic_cast<core::cuda::CudaStream *>(
              core::GetDeviceGuardImpl(device.type())->GetStream(device))
              ->cuda_stream();
      const size_t n = a->NumElements();
      const auto *fp32 = static_cast<const float *>(x->DataPtr());
      const auto *bf16 = static_cast<const nv_bfloat16 *>(y->DataPtr());
      auto *output = static_cast<float *>(out->DataPtr());
      if (same) {
        const dim3 block = ChooseBlockDims(n);
        const dim3 grid(std::min<size_t>(CEIL_DIV(n, block.x), 65535));
        BinaryForwardKernelNoBroadcast<<<grid, block, 0, stream>>>(
            output,
            [] __device__(float u, nv_bfloat16 v) {
              return Add(u, __bfloat162float(v));
            },
            fp32, bf16, n);
      } else {
        constexpr size_t kThreads = 256;
        const dim3 grid(std::min<size_t>(CEIL_DIV(width, kThreads), 65535),
                        std::min<size_t>(n / width, 65535));
        AddForwardRowsKernel<<<grid, kThreads, 0, stream>>>(bf16, fp32, output,
                                                            n / width, width);
      }
      CUDA_CHECK(cudaGetLastError());
      return out;
    }
  }
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Add(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

namespace {
// [*, suffix] + [suffix] has one independent reduction per column. Keep
// adjacent threads on adjacent columns and sum rows in logical order. Both
// outputs are assigned once, so this path needs neither atomics nor a fill.
__global__ void AddBackwardRowsKernel(const float *__restrict__ dy,
                                      float *__restrict__ da,
                                      float *__restrict__ db, size_t count,
                                      size_t width) {
  for (size_t col = blockIdx.x * blockDim.x + threadIdx.x; col < width;
       col += blockDim.x * gridDim.x) {
    float total = 0.f;
    // Issue independent loads together but accumulate in the original order.
    constexpr size_t kChunk = 16;
    size_t i = col;
    for (; i + (kChunk - 1) * width < count; i += kChunk * width) {
      float values[kChunk];
#pragma unroll
      for (size_t j = 0; j < kChunk; ++j) {
        values[j] = dy[i + j * width];
      }
#pragma unroll
      for (size_t j = 0; j < kChunk; ++j) {
        da[i + j * width] = values[j];
        total += values[j];
      }
    }
    for (; i < count; i += width) {
      const float value = dy[i];
      da[i] = value;
      total += value;
    }
    db[col] = total;
  }
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  if (a_dims != b_dims && grad_output->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dims() == a_dims && grad_output->IsContiguous() &&
      IsStridedViewMode()) {
    const size_t width = BroadcastRowWidth(a_dims, b_dims);
    const size_t count = grad_output->NumElements();
    // The generic kernel exposes more parallelism for narrow or long sums.
    constexpr size_t kThreads = 256;
    if (width >= kThreads && count > width && count / width <= 256) {
      const auto device = grad_output->GetDevice();
      auto da = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32, device);
      auto db = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32, device);
      const auto stream =
          dynamic_cast<core::cuda::CudaStream *>(
              core::GetDeviceGuardImpl(device.type())->GetStream(device))
              ->cuda_stream();
      const int blocks =
          static_cast<int>(std::min<size_t>(CEIL_DIV(width, kThreads), 65535));
      AddBackwardRowsKernel<<<blocks, kThreads, 0, stream>>>(
          static_cast<const float *>(grad_output->DataPtr()),
          static_cast<float *>(da->DataPtr()),
          static_cast<float *>(db->DataPtr()), count, width);
      CUDA_CHECK(cudaGetLastError());
      return {da, db};
    }
  }
  auto fn = [] __device__(auto x, auto y) { return decltype(x){1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn, fn);
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Add(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [] __device__(auto x) {
                                  return common::cuda::Cast<decltype(x)>(1);
                                });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Sub(x, y); });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  auto fn_a = [] __device__(auto x, auto y) { return decltype(x){1}; };
  auto fn_b = [] __device__(auto x, auto y) { return decltype(x){-1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn_a,
                        fn_b);
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Mul(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(), return BinaryBackward(
                                grad_output, a, b, a->Dims(), b->Dims(),
                                [] __device__(auto, auto y) { return y; },
                                [] __device__(auto x, auto) { return x; });
      , WRAP({
        LOG_LOC(FATAL, "CUDA MulBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Mul(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [scalar] __device__(auto x) {
                                  return static_cast<decltype(x)>(scalar);
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Div(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(),
      return BinaryBackward(
          grad_output, a, b, a->Dims(), b->Dims(),
          [] __device__(auto, auto y) { return Reciprocal(y); },
          [] __device__(auto x, auto y) { return Div(Neg(x), Mul(y, y)); });
      , WRAP({
        LOG_LOC(FATAL, "CUDA DivBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Sigmoid(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto x) {
                                  return Mul(x, Sub(decltype(x){1}, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidBackward)

#undef REGISTER_CUDA_ELEMENTWISE_KERNEL
