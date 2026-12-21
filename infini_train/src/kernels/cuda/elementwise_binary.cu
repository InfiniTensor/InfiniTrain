#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/broadcast_match.h"
#include "infini_train/src/kernels/cuda/common/elementwise_common.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;

template <typename T, typename Func>
__global__ void BinaryForwardKernel(
    T* output, Func fn, const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout layout,
    const T* a, const T* b, size_t count) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int64_t ai, bi;
    CudaOffsets2(i, layout.ndim, layout.out_strides, layout.a_strides,
                 layout.b_strides, ai, bi);
    output[i] = fn(a[ai], b[bi]);
  }
}

// Contiguous inputs and output share a single linear index.
template <int Width, typename T, typename Func>
__global__ void BinaryForwardKernelNoBroadcast(T* __restrict__ output, Func fn,
                                               const T* __restrict__ a,
                                               const T* __restrict__ b,
                                               size_t vectors) {
  using Vec = CudaVector<T, Width>;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vectors; i += step) {
    const Vec av = reinterpret_cast<const Vec*>(a)[i];
    const Vec bv = reinterpret_cast<const Vec*>(b)[i];
    Vec result;
#pragma unroll
    for (int j = 0; j < Width; ++j)
      result.lanes[j] = fn(av.lanes[j], bv.lanes[j]);
    reinterpret_cast<Vec*>(output)[i] = result;
  }
}

template <int Width, BroadcastKind Kind, bool BroadcastB, typename T,
          typename Func>
__global__ void BinaryForwardBroadcastKernel(T* out, Func fn, const T* full,
                                             const T* small, size_t vectors,
                                             uint32_t inner_vectors) {
  using Vec = CudaVector<T, Width>;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vectors; i += step) {
    const Vec x = reinterpret_cast<const Vec*>(full)[i];
    Vec y;
    if constexpr (Kind == BroadcastKind::kInner) {
      y = reinterpret_cast<const Vec*>(
          small)[static_cast<uint32_t>(i) % inner_vectors];
    } else {
      const T scalar = small[Kind == BroadcastKind::kScalar
                                 ? 0
                                 : static_cast<uint32_t>(i) / inner_vectors];
#pragma unroll
      for (int j = 0; j < Width; ++j) y.lanes[j] = scalar;
    }
    Vec result;
#pragma unroll
    for (int j = 0; j < Width; ++j) {
      result.lanes[j] =
          BroadcastB ? fn(x.lanes[j], y.lanes[j]) : fn(y.lanes[j], x.lanes[j]);
    }
    reinterpret_cast<Vec*>(out)[i] = result;
  }
}

template <int PairsPerThread, bool BroadcastB, bool AffinePair, typename T,
          typename Func>
__global__ void BinaryForwardPairBroadcastKernel(T* out, Func fn, const T* pair,
                                                 const T* table,
                                                 PairBroadcastLayout layout,
                                                 uint32_t vectors) {
  using Vec = CudaVector<T, 2 * PairsPerThread>;
  static_assert(sizeof(Vec) <= 16);
  const uint32_t k_vecs = layout.k_pairs / PairsPerThread;
  for (uint32_t q = blockIdx.x * blockDim.x + threadIdx.x; q < vectors;
       q += gridDim.x * blockDim.x) {
    uint32_t table_vec;
    int64_t pair_offset;
    if constexpr (AffinePair) {
      pair_offset = q * PairsPerThread * layout.affine_step;
      if (layout.h_bcast == 1) {
        table_vec = layout.b_outer == 1 ? q : q % (layout.t_mid * k_vecs);
      } else {
        table_vec = k_vecs == 1 ? 0 : q % k_vecs;
        if (layout.t_mid != 1) {
          uint32_t t = q / (k_vecs * layout.h_bcast);
          if (layout.b_outer != 1) t %= layout.t_mid;
          table_vec += t * k_vecs;
        }
      }
    } else {
      const uint32_t k = k_vecs == 1 ? 0 : q % k_vecs;
      uint32_t rem = k_vecs == 1 ? q : q / k_vecs;
      uint32_t h = 0;
      if (layout.h_bcast != 1) {
        if (layout.t_mid == 1 && layout.b_outer == 1) {
          h = rem;
          rem = 0;
        } else {
          h = rem % layout.h_bcast;
          rem /= layout.h_bcast;
        }
      }
      uint32_t t = rem, b = 0;
      if (layout.b_outer != 1) {
        t = layout.t_mid == 1 ? 0 : rem % layout.t_mid;
        b = layout.t_mid == 1 ? rem : rem / layout.t_mid;
      }
      table_vec = t * k_vecs + k;
      pair_offset = b * layout.pair_b_stride + t * layout.pair_t_stride +
                    h * layout.pair_h_stride +
                    k * PairsPerThread * layout.pair_k_stride;
    }

    const Vec values = reinterpret_cast<const Vec*>(table)[table_vec];
    Vec result;
#pragma unroll
    for (int j = 0; j < PairsPerThread; ++j) {
      const T scalar = pair[pair_offset + j * layout.pair_k_stride];
#pragma unroll
      for (int lane = 2 * j; lane < 2 * j + 2; ++lane) {
        result.lanes[lane] = BroadcastB ? fn(values.lanes[lane], scalar)
                                        : fn(scalar, values.lanes[lane]);
      }
    }
    reinterpret_cast<Vec*>(out)[q] = result;
  }
}

template <typename T, typename Func>
bool LaunchPairBroadcast(const Tensor& a, const Tensor& b, T* out, Func fn,
                         uint32_t count, const PairBroadcastLayout& layout,
                         bool broadcast_b, cudaStream_t stream) {
  const T* pair = static_cast<const T*>((broadcast_b ? b : a).DataPtr());
  const T* table = static_cast<const T*>((broadcast_b ? a : b).DataPtr());
  if (!IsVectorAligned<2 * sizeof(T)>(table, out)) return false;
  const auto launch = [&]<int width, bool bcast_b>() {
    const uint32_t vectors = count / (2 * width);
    const auto blocks = ElementwiseBlocks(vectors);
    if (layout.affine_step > 0) {
      BinaryForwardPairBroadcastKernel<width, bcast_b, true>
          <<<blocks, 256, 0, stream>>>(out, fn, pair, table, layout, vectors);
      CUDA_CHECK(cudaGetLastError());
    } else {
      BinaryForwardPairBroadcastKernel<width, bcast_b, false>
          <<<blocks, 256, 0, stream>>>(out, fn, pair, table, layout, vectors);
      CUDA_CHECK(cudaGetLastError());
    }
  };
  const auto select = [&]<bool bcast_b>() {
    if constexpr (sizeof(T) <= 4) {
      if (layout.k_pairs % 2 == 0 &&
          IsVectorAligned<4 * sizeof(T)>(table, out)) {
        launch.template operator()<2, bcast_b>();
        return;
      }
    }
    launch.template operator()<1, bcast_b>();
  };
  if (broadcast_b)
    select.template operator()<true>();
  else
    select.template operator()<false>();
  return true;
}

template <typename T, typename Func>
bool TryBroadcastForward(const Tensor& a, const Tensor& b, T* out, Func fn,
                         size_t count, const CudaBinaryLayout& layout,
                         cudaStream_t stream) {
  if (count == 0 || count > UINT32_MAX) return false;
  const bool contiguous = a.IsContiguous() && b.IsContiguous();
  if (!contiguous || (a.NumElements() != 1 && b.NumElements() != 1)) {
    PairBroadcastLayout pairs;
    const bool pair_b =
        layout.ndim > 0 && layout.b_strides[layout.ndim - 1] == 0;
    if (MatchPairBroadcast(layout, pair_b, pairs))
      return LaunchPairBroadcast(a, b, out, fn, static_cast<uint32_t>(count),
                                 pairs, pair_b, stream);
  }
  if (!contiguous) return false;
  const bool broadcast_b = b.NumElements() < a.NumElements();
  const Tensor& small = broadcast_b ? b : a;
  const T* small_ptr = static_cast<const T*>(small.DataPtr());
  const T* full_ptr = static_cast<const T*>((broadcast_b ? a : b).DataPtr());
  const auto kind =
      small.NumElements() == 1
          ? BroadcastKind::kScalar
          : ClassifyBroadcast(
                layout, broadcast_b ? layout.a_strides : layout.b_strides,
                broadcast_b ? layout.b_strides : layout.a_strides);
  if (kind == BroadcastKind::kGeneral) return false;
  const size_t inner = kind == BroadcastKind::kScalar
                           ? count
                           : static_cast<size_t>(layout.dims[1]);
  const auto launch = [&]<int width, BroadcastKind pattern>() {
    const size_t vectors = count / width;
    const auto blocks = ElementwiseBlocks(vectors);
    const auto inner_vectors = static_cast<uint32_t>(inner / width);
    if (broadcast_b) {
      BinaryForwardBroadcastKernel<width, pattern, true>
          <<<blocks, 256, 0, stream>>>(out, fn, full_ptr, small_ptr, vectors,
                                       inner_vectors);
      CUDA_CHECK(cudaGetLastError());
    } else {
      BinaryForwardBroadcastKernel<width, pattern, false>
          <<<blocks, 256, 0, stream>>>(out, fn, full_ptr, small_ptr, vectors,
                                       inner_vectors);
      CUDA_CHECK(cudaGetLastError());
    }
  };
  const auto select = [&]<int width>() {
    if (kind == BroadcastKind::kScalar)
      launch.template operator()<width, BroadcastKind::kScalar>();
    else if (kind == BroadcastKind::kInner)
      launch.template operator()<width, BroadcastKind::kInner>();
    else
      launch.template operator()<width, BroadcastKind::kOuter>();
  };
  if (inner % kVecSize<T> == 0 &&
      IsVectorAligned(out, full_ptr,
                      kind == BroadcastKind::kInner ? small_ptr : nullptr))
    select.template operator()<kVecSize<T>>();
  else
    select.template operator()<1>();
  return true;
}

template <typename T, typename Func>
void LaunchBinaryForward(Func func, Tensor& output, const Tensor& a,
                         const Tensor& b) {
  const size_t count = output.NumElements();
  if (!count) return;
  const auto stream = GetCudaStream(output.GetDevice());
  auto* out = static_cast<T*>(output.DataPtr());
  const auto* a_ptr = static_cast<const T*>(a.DataPtr());
  const auto* b_ptr = static_cast<const T*>(b.DataPtr());

  if (a.Dims() == b.Dims() && a.IsContiguous() && b.IsContiguous()) {
    const auto launch = [&]<int width>() {
      const size_t vectors = count / width;
      const dim3 block = ChooseBlockDims(vectors);
      const dim3 grid(ElementwiseBlocks(vectors, block.x));
      BinaryForwardKernelNoBroadcast<width>
          <<<grid, block, 0, stream>>>(out, func, a_ptr, b_ptr, vectors);
      CUDA_CHECK(cudaGetLastError());
    };
    constexpr int width = kVecSize<T>;
    if (count >= 4096 && count % width == 0 &&
        IsVectorAligned(a_ptr, b_ptr, out))
      launch.template operator()<width>();
    else
      launch.template operator()<1>();
    return;
  }

  const auto layout = MakeCudaBinaryBroadcastLayout(
      output.Dims(), {a.Dims(), a.Strides()}, {b.Dims(), b.Strides()});
  if (TryBroadcastForward(a, b, out, func, count, layout, stream)) return;
  BinaryForwardKernel<<<ElementwiseBlocks(count), 256, 0, stream>>>(
      out, func, layout, a_ptr, b_ptr, count);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Func>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor>& a,
                                      const std::shared_ptr<Tensor>& b,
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
  const auto& a_shape = a->Dims();
  const auto& b_shape = b->Dims();
  // Reuse an operand's shape for scalar, row and column broadcasts.
  const auto make_output = [&](const std::vector<int64_t>& dims) {
    return std::make_shared<Tensor>(dims, promoted_type, a->GetDevice());
  };
  auto output =
      a_shape == b_shape || BroadcastMatches(a_shape, b_shape, a_shape)
          ? make_output(a_shape)
      : BroadcastMatches(a_shape, b_shape, b_shape)
          ? make_output(b_shape)
          : make_output(layout::BroadcastShape(a_shape, b_shape));

  switch (promoted_type) {
    case DataType::kFLOAT64:
      LaunchBinaryForward<double>(binary_fn, *output, *a_promoted, *b_promoted);
      break;
    case DataType::kFLOAT32:
      LaunchBinaryForward<float>(binary_fn, *output, *a_promoted, *b_promoted);
      break;
    case DataType::kBFLOAT16:
      LaunchBinaryForward<nv_bfloat16>(binary_fn, *output, *a_promoted,
                                       *b_promoted);
      break;
    case DataType::kFLOAT16:
      LaunchBinaryForward<half>(binary_fn, *output, *a_promoted, *b_promoted);
      break;
    case DataType::kINT64:
      LaunchBinaryForward<int64_t>(binary_fn, *output, *a_promoted,
                                   *b_promoted);
      break;
    default:
      LOG_LOC(FATAL, "CUDA binary forward: 'Unsupported data type'");
  }

  return output;
}

// Contiguous inputs and gradients share a single linear index.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastFast(
    T* __restrict__ outA, T* __restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T* __restrict__ grad_out, const T* __restrict__ inA,
    const T* __restrict__ inB) {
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
    T* __restrict__ outA, T* __restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T* __restrict__ grad_out, const T* __restrict__ inA,
    const T* __restrict__ inB) {
  using VecT = CudaVector<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;

    // 128-bit vectorized loads
    VecT g_vec = *reinterpret_cast<const VecT*>(&grad_out[base]);
    VecT a_vec, b_vec;
    if (inA) {
      a_vec = *reinterpret_cast<const VecT*>(&inA[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        a_vec.lanes[i] = T(0);
      }
    }
    if (inB) {
      b_vec = *reinterpret_cast<const VecT*>(&inB[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        b_vec.lanes[i] = T(0);
      }
    }

    // Element-wise computation
    VecT outA_vec, outB_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      outA_vec.lanes[i] =
          Mul<T>(g_vec.lanes[i], fn_a(a_vec.lanes[i], b_vec.lanes[i]));
      outB_vec.lanes[i] =
          Mul<T>(g_vec.lanes[i], fn_b(a_vec.lanes[i], b_vec.lanes[i]));
    }

    // 128-bit vectorized stores
    *reinterpret_cast<VecT*>(&outA[base]) = outA_vec;
    *reinterpret_cast<VecT*>(&outB[base]) = outB_vec;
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

template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryStridedBackward(
    T* da, T* db, const T* g, const T* a, const T* b, FuncA fa, FuncB fb,
    size_t count, const INFINITRAIN_GRID_CONSTANT CudaTernaryLayout layout) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int64_t gi, ai, bi;
    CudaOffsets3(i, layout.ndim, layout.out_strides, layout.a_strides,
                 layout.b_strides, layout.c_strides, gi, ai, bi);
    const T x = a ? a[ai] : T(0), y = b ? b[bi] : T(0);
    da[i] = Mul(g[gi], fa(x, y));
    db[i] = Mul(g[gi], fb(x, y));
  }
}

template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardSameLayout(
    T* da, T* db, const T* g, const T* a, const T* b, FuncA fa, FuncB fb,
    size_t count, const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int64_t src =
        CudaOffset(i, layout.ndim, layout.out_strides, layout.in_strides);
    const T x = a ? a[src] : T(0), y = b ? b[src] : T(0);
    da[i] = Mul(g[src], fa(x, y));
    db[i] = Mul(g[src], fb(x, y));
  }
}

template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardTiled2DTransposeKernel(T* da, T* db, const T* g,
                                                     const T* a, const T* b,
                                                     FuncA fa, FuncB fb,
                                                     size_t rows, size_t cols) {
  // Raw storage avoids dynamic initialization of half-precision shared arrays.
  alignas(T) __shared__ unsigned char storage_a[32 * 33 * sizeof(T)];
  alignas(T) __shared__ unsigned char storage_b[32 * 33 * sizeof(T)];
  auto* tile_a = reinterpret_cast<T(*)[33]>(storage_a);
  auto* tile_b = reinterpret_cast<T(*)[33]>(storage_b);
  const size_t row_tile = static_cast<size_t>(blockIdx.x) * 32;
  const size_t col_step = static_cast<size_t>(gridDim.y) * 32;
  for (size_t col_tile = static_cast<size_t>(blockIdx.y) * 32; col_tile < cols;
       col_tile += col_step) {
#pragma unroll
    for (int offset = 0; offset < 32; offset += 8) {
      const size_t row = row_tile + threadIdx.x;
      const size_t col = col_tile + threadIdx.y + offset;
      if (row < rows && col < cols) {
        const size_t src = col * rows + row;
        const T x = a ? a[src] : T(0), y = b ? b[src] : T(0);
        tile_a[threadIdx.y + offset][threadIdx.x] = Mul(g[src], fa(x, y));
        tile_b[threadIdx.y + offset][threadIdx.x] = Mul(g[src], fb(x, y));
      }
    }
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < 32; offset += 8) {
      const size_t row = row_tile + threadIdx.y + offset;
      const size_t col = col_tile + threadIdx.x;
      if (row < rows && col < cols) {
        da[row * cols + col] = tile_a[threadIdx.x][threadIdx.y + offset];
        db[row * cols + col] = tile_b[threadIdx.x][threadIdx.y + offset];
      }
    }
    if (col_tile + col_step < cols) __syncthreads();
  }
}

template <typename T>
using BroadcastAccum =
    std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename T>
__device__ BroadcastAccum<T> AddPartial(BroadcastAccum<T> sum, T value) {
  if constexpr (std::is_same_v<T, double>) {
    return __dadd_rn(sum, value);
  } else {
    return __fadd_rn(sum, common::cuda::Cast<float>(value));
  }
}

template <int Width, typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardRowBroadcastKernel(
    T* da, T* db, const T* g, const T* a, const T* b, FuncA fa, FuncB fb,
    size_t rows, size_t cols,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout outer) {
  using Reduce = cub::BlockReduce<BroadcastAccum<T>, 256>;
  __shared__ typename Reduce::TempStorage scratch;
  using Vec = CudaVector<T, Width>;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    int64_t g_base, a_base;
    RowOffsets(row, cols, outer, g_base, a_base);
    const T y = b ? b[row] : T(0);
    BroadcastAccum<T> sum = 0;
    for (size_t v = threadIdx.x; v < cols / Width; v += blockDim.x) {
      const Vec gv = reinterpret_cast<const Vec*>(g + g_base)[v];
      Vec av{};
      if (a) av = reinterpret_cast<const Vec*>(a + a_base)[v];
      Vec result;
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        const T x = a ? av.lanes[i] : T(0);
        result.lanes[i] = Mul(gv.lanes[i], fa(x, y));
        sum = AddPartial(sum, Mul(gv.lanes[i], fb(x, y)));
      }
      reinterpret_cast<Vec*>(da + row * cols)[v] = result;
    }
    const auto total = Reduce(scratch).Sum(sum);
    if (threadIdx.x == 0) db[row] = common::cuda::Cast<T>(total);
    __syncthreads();
  }
}

constexpr size_t kBinaryTileRows = 64;

template <int Width, typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardColBroadcastKernel(
    T* da, T* db, const T* g, const T* a, const T* b, FuncA fa, FuncB fb,
    size_t rows, size_t cols, size_t tile_rows,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout outer,
    BroadcastAccum<T>* partial) {
  using Vec = CudaVector<T, Width>;
  const size_t col_vecs = cols / Width;
  const size_t cv = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cv >= col_vecs) return;
  Vec yv{};
  if (b) yv = reinterpret_cast<const Vec*>(b)[cv];
  BroadcastAccum<T> sum[Width] = {};
  for (size_t tile = static_cast<size_t>(blockIdx.y) * tile_rows; tile < rows;
       tile += static_cast<size_t>(gridDim.y) * tile_rows) {
    const size_t end = min(rows, tile + tile_rows);
    for (size_t row = tile; row < end; ++row) {
      int64_t g_base, a_base;
      RowOffsets(row, cols, outer, g_base, a_base);
      const Vec gv = reinterpret_cast<const Vec*>(g + g_base)[cv];
      Vec av{};
      if (a) av = reinterpret_cast<const Vec*>(a + a_base)[cv];
      Vec da_vec;
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        const T x = a ? av.lanes[i] : T(0);
        const T y = b ? yv.lanes[i] : T(0);
        da_vec.lanes[i] = Mul(gv.lanes[i], fa(x, y));
        sum[i] = AddPartial(sum[i], Mul(gv.lanes[i], fb(x, y)));
      }
      reinterpret_cast<Vec*>(da + row * cols)[cv] = da_vec;
    }
  }
  if (gridDim.y == 1) {
    Vec db_vec;
#pragma unroll
    for (int i = 0; i < Width; ++i)
      db_vec.lanes[i] = common::cuda::Cast<T>(sum[i]);
    reinterpret_cast<Vec*>(db)[cv] = db_vec;
  } else {
    const size_t base = static_cast<size_t>(blockIdx.y) * cols + cv * Width;
#pragma unroll
    for (int i = 0; i < Width; ++i) partial[base + i] = sum[i];
  }
}

// Each lane reduces one output column across the partial rows.
template <typename T>
__global__ void ReduceColumnPartials(const BroadcastAccum<T>* partial,
                                     T* output, size_t rows, size_t cols) {
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  BroadcastAccum<T> sum = 0;
  for (size_t row = 0; row < rows; ++row) sum += partial[row * cols + col];
  output[col] = common::cuda::Cast<T>(sum);
}

template <typename T, typename FuncA, typename FuncB>
void LaunchDenseNoBroadcastBackward(Tensor& grad_a, Tensor& grad_b,
                                    const Tensor& grad, const Tensor* a,
                                    const Tensor* b, FuncA fa, FuncB fb,
                                    cudaStream_t stream) {
  T* da = static_cast<T*>(grad_a.DataPtr());
  T* db = static_cast<T*>(grad_b.DataPtr());
  const T* g = static_cast<const T*>(grad.DataPtr());
  const T* x = a ? static_cast<const T*>(a->DataPtr()) : nullptr;
  const T* y = b ? static_cast<const T*>(b->DataPtr()) : nullptr;
  const size_t count = grad.NumElements();
  constexpr int width = kVecSize<T>;
  if (count >= width && IsVectorAligned(da, db, g, x, y)) {
    const size_t vectors = count / width;
    const dim3 block(static_cast<unsigned>(std::min<size_t>(vectors, 256)));
    const dim3 grid(ElementwiseBlocks(vectors, block.x));
    BinaryBackwardKernelNoBroadcastVectorized<T, width>
        <<<grid, block, 0, stream>>>(da, db, fa, fb, count, g, x, y);
    CUDA_CHECK(cudaGetLastError());
  } else {
    const dim3 block = ChooseBlockDims(count);
    const dim3 grid(ElementwiseBlocks(count, block.x));
    BinaryBackwardKernelNoBroadcastFast<<<grid, block, 0, stream>>>(
        da, db, fa, fb, count, g, x, y);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <typename T, typename FuncA, typename FuncB>
bool TryLayoutBackward(std::shared_ptr<Tensor>& grad_a,
                       std::shared_ptr<Tensor>& grad_b, const Tensor& grad,
                       const std::vector<int64_t>& a_dims,
                       const std::vector<int64_t>& b_dims, const Tensor* a,
                       const Tensor* b, FuncA fa, FuncB fb, bool same_shape,
                       cudaStream_t stream) {
  const auto& dims = grad.Dims();
  if (a_dims != dims) return false;
  const T* g = static_cast<const T*>(grad.DataPtr());
  const T* x = a ? static_cast<const T*>(a->DataPtr()) : nullptr;
  const T* y = b ? static_cast<const T*>(b->DataPtr()) : nullptr;
  const auto allocate_grads = [&] {
    grad_a = std::make_shared<Tensor>(a_dims, grad.Dtype(), grad.GetDevice());
    grad_b = std::make_shared<Tensor>(b_dims, grad.Dtype(), grad.GetDevice());
    return std::pair{static_cast<T*>(grad_a->DataPtr()),
                     static_cast<T*>(grad_b->DataPtr())};
  };
  const auto& gs = grad.Strides();
  if (same_shape) {
    if ((a && a != &grad && a->Strides() != gs) ||
        (b && b != &grad && b->Strides() != gs))
      return false;
    const auto [da, db] = allocate_grads();
    if (dims.size() == 2 && gs[0] == 1 && gs[1] == dims[0] &&
        dims[0] <= static_cast<int64_t>(INT32_MAX) * 32) {
      const dim3 grid(static_cast<unsigned>(CEIL_DIV(dims[0], 32)),
                      static_cast<unsigned>(
                          std::min<int64_t>(CEIL_DIV(dims[1], 32), 65535)));
      BinaryBackwardTiled2DTransposeKernel<<<grid, dim3(32, 8), 0, stream>>>(
          da, db, g, x, y, fa, fb, dims[0], dims[1]);
      CUDA_CHECK(cudaGetLastError());
    } else {
      const auto layout = MakeCudaUnaryLayout(dims, gs);
      BinaryBackwardSameLayout<<<ElementwiseBlocks(grad.NumElements()), 256, 0,
                                 stream>>>(da, db, g, x, y, fa, fb,
                                           grad.NumElements(), layout);
      CUDA_CHECK(cudaGetLastError());
    }
    return true;
  }
  if (b && !b->IsContiguous()) return false;
  const auto a_strides = layout::ContiguousStrides(a_dims);
  const auto b_strides = layout::ContiguousStrides(b_dims);
  const auto shape = MakeCudaBinaryBroadcastLayout(dims, {a_dims, a_strides},
                                                   {b_dims, b_strides});
  BroadcastKind kind;
  size_t rows, cols;
  if (!MatchBackwardBroadcast2D(dims, grad.NumElements(), layout::Numel(b_dims),
                                std::span(shape.dims, shape.ndim),
                                std::span(shape.a_strides, shape.ndim),
                                std::span(shape.b_strides, shape.ndim), kind,
                                rows, cols))
    return false;
  if (cols > static_cast<size_t>(INT32_MAX) * 256) return false;

  // Find the physical row bases, verifying that every logical column in a
  // collapsed row remains adjacent in both inputs.
  CudaBinaryLayout outer{};
  if (!grad.IsContiguous() || (a && !a->IsContiguous())) {
    const auto& as = a ? a->Strides() : gs;
    size_t split = dims.size();
    int64_t contiguous = 1;
    while (static_cast<size_t>(contiguous) < cols) {
      --split;
      if (dims[split] != 1 &&
          (gs[split] != contiguous || as[split] != contiguous))
        return false;
      contiguous *= dims[split];
    }
    outer = MakeCudaBinaryLayout(std::span(dims).first(split),
                                 std::span(gs).first(split),
                                 std::span(as).first(split));
  }
  const auto [da, db] = allocate_grads();
  const auto rows_aligned = [&](auto... extra) {
    if (cols % kVecSize<T> != 0 || !IsVectorAligned(da, g, x, extra...))
      return false;
    for (int d = 0; d < outer.ndim; ++d) {
      if (outer.a_strides[d] % kVecSize<T> != 0 ||
          outer.b_strides[d] % kVecSize<T> != 0)
        return false;
    }
    return true;
  };
  if (kind == BroadcastKind::kOuter) {
    const auto blocks = static_cast<unsigned>(std::min<size_t>(rows, 65535));
    auto launch = [&]<int width>() {
      BinaryBackwardRowBroadcastKernel<width><<<blocks, 256, 0, stream>>>(
          da, db, g, x, y, fa, fb, rows, cols, outer);
      CUDA_CHECK(cudaGetLastError());
    };
    if (rows_aligned())
      launch.template operator()<kVecSize<T>>();
    else
      launch.template operator()<1>();
    return true;
  }
  const bool vectorize_cols = cols / kVecSize<T> >= 256 && rows_aligned(db, y);
  const size_t active_vecs = vectorize_cols ? cols / kVecSize<T> : cols;
  const unsigned block_x = static_cast<unsigned>(ChooseBlockSize(active_vecs));
  const unsigned col_blocks =
      static_cast<unsigned>(CEIL_DIV(active_vecs, block_x));
  // More rows per tile bound the scratch allocation on very wide tensors.
  constexpr size_t kWorkspaceBytes = 4 * 1024 * 1024;
  using AccumT = BroadcastAccum<T>;
  constexpr auto accum_dtype =
      std::is_same_v<AccumT, double> ? DataType::kFLOAT64 : DataType::kFLOAT32;
  const size_t max_tiles =
      std::clamp<size_t>(kWorkspaceBytes / sizeof(AccumT) / cols, 1, 65535);
  size_t tile_rows = kBinaryTileRows;
  size_t row_tiles = 1;
  if (rows <= 16) {
    tile_rows = rows;
    row_tiles = 1;
  } else {
    constexpr size_t kTargetBlocks = 64;
    const size_t target_tiles = CEIL_DIV(kTargetBlocks, col_blocks);
    tile_rows = std::clamp<size_t>(rows / std::max<size_t>(target_tiles, 1), 8,
                                   kBinaryTileRows);
    row_tiles = CEIL_DIV(rows, tile_rows);
  }
  const auto tiles = static_cast<unsigned>(std::min(row_tiles, max_tiles));
  std::optional<Tensor> workspace;
  AccumT* partial = nullptr;
  if (tiles > 1) {
    workspace.emplace(std::vector<int64_t>{static_cast<int64_t>(tiles),
                                           static_cast<int64_t>(cols)},
                      accum_dtype, grad.GetDevice());
    partial = static_cast<AccumT*>(workspace->DataPtr());
  }
  const auto launch = [&]<int width>() {
    BinaryBackwardColBroadcastKernel<width>
        <<<dim3(col_blocks, tiles), block_x, 0, stream>>>(
            da, db, g, x, y, fa, fb, rows, cols, tile_rows, outer, partial);
    CUDA_CHECK(cudaGetLastError());
  };
  if (vectorize_cols)
    launch.template operator()<kVecSize<T>>();
  else
    launch.template operator()<1>();
  if (tiles > 1) {
    const auto blocks = static_cast<unsigned>(CEIL_DIV(cols, 256));
    ReduceColumnPartials<T>
        <<<blocks, 256, 0, stream>>>(partial, db, tiles, cols);
    CUDA_CHECK(cudaGetLastError());
  }
  return true;
}

template <typename FuncA, typename FuncB>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b,
    const std::vector<int64_t>& a_dims, const std::vector<int64_t>& b_dims,
    FuncA fn_a, FuncB fn_b) {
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

  const auto& out_dims = grad_output->Dims();
  const bool same_shape = a_dims == b_dims;
  if (same_shape) {
    CHECK(a_dims == out_dims);
  } else {
    CHECK(BroadcastMatches(a_dims, b_dims, out_dims));
  }

  auto promote_if_needed = [&](std::shared_ptr<Tensor>& t,
                               const std::vector<int64_t>& expected_dims) {
    if (t) {
      CHECK(t->Dims() == expected_dims);
      if (t->Dtype() != promoted_type) {
        t = std::make_shared<Tensor>(t->To(promoted_type));
      }
    }
  };
  promote_if_needed(a_promoted, a_dims);
  promote_if_needed(b_promoted, b_dims);
  if (dtype != promoted_type) {
    grad_output_promoted =
        std::make_shared<Tensor>(grad_output_promoted->To(promoted_type));
  }

  const auto make_grad = [&](const std::vector<int64_t>& dims) {
    return std::make_shared<Tensor>(dims, promoted_type, device);
  };
  if (!grad_output->NumElements()) {
    auto grad_a = make_grad(a_dims);
    auto grad_b = make_grad(b_dims);
    grad_a->Fill(0.0f);
    grad_b->Fill(0.0f);
    return {grad_a, grad_b};
  }
  const bool dense_no_broadcast = same_shape &&
                                  grad_output_promoted->IsContiguous() &&
                                  (!a_promoted || a_promoted->IsContiguous()) &&
                                  (!b_promoted || b_promoted->IsContiguous());
  const auto stream = GetCudaStream(device);
  std::shared_ptr<Tensor> grad_a, grad_b;
  const auto try_fast_path = [&]<typename T>() {
    if (dense_no_broadcast) {
      grad_a = make_grad(a_dims);
      grad_b = make_grad(b_dims);
      LaunchDenseNoBroadcastBackward<T>(*grad_a, *grad_b, *grad_output_promoted,
                                        a_promoted.get(), b_promoted.get(),
                                        fn_a, fn_b, stream);
      return true;
    }
    return TryLayoutBackward<T>(grad_a, grad_b, *grad_output_promoted, a_dims,
                                b_dims, a_promoted.get(), b_promoted.get(),
                                fn_a, fn_b, same_shape, stream);
  };
  if ((promoted_type == DataType::kFLOAT64 &&
       try_fast_path.template operator()<double>()) ||
      (promoted_type == DataType::kFLOAT32 &&
       try_fast_path.template operator()<float>()) ||
      (promoted_type == DataType::kBFLOAT16 &&
       try_fast_path.template operator()<nv_bfloat16>()) ||
      (promoted_type == DataType::kFLOAT16 &&
       try_fast_path.template operator()<half>())) {
    return {grad_a, grad_b};
  }

  // Preserve a dense gradient per logical element, then sum broadcast axes.
  auto da = make_grad(out_dims);
  auto db = make_grad(out_dims);
  const auto strides = [](const std::shared_ptr<Tensor>& t) {
    return t ? BroadcastStrides{t->Dims(), t->Strides()} : BroadcastStrides{};
  };
  const auto meta =
      MakeCudaTernaryBroadcastLayout(out_dims, strides(grad_output_promoted),
                                     strides(a_promoted), strides(b_promoted));
  auto launch = [&]<typename T>() {
    BinaryStridedBackward<<<ElementwiseBlocks(grad_output->NumElements()), 256,
                            0, stream>>>(
        static_cast<T*>(da->DataPtr()), static_cast<T*>(db->DataPtr()),
        static_cast<const T*>(grad_output_promoted->DataPtr()),
        a_promoted ? static_cast<const T*>(a_promoted->DataPtr()) : nullptr,
        b_promoted ? static_cast<const T*>(b_promoted->DataPtr()) : nullptr,
        fn_a, fn_b, grad_output->NumElements(), meta);
    CUDA_CHECK(cudaGetLastError());
  };
  if (promoted_type == DataType::kFLOAT64) {
    launch.template operator()<double>();
  } else if (promoted_type == DataType::kFLOAT32) {
    launch.template operator()<float>();
  } else if (promoted_type == DataType::kBFLOAT16) {
    launch.template operator()<nv_bfloat16>();
  } else if (promoted_type == DataType::kFLOAT16) {
    launch.template operator()<half>();
  } else {
    throw std::invalid_argument("Unsupported CUDA binary gradient dtype");
  }
  auto reduce = [&](const std::shared_ptr<Tensor>& t,
                    const std::vector<int64_t>& dims) {
    return dims == out_dims
               ? t
               : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                     {device.type(), "ExpandBackward"}, t, dims);
  };
  return {reduce(da, a_dims), reduce(db, b_dims)};
}
}  // namespace

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor>& a,
                                      const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x == y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x < y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x <= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x > y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x >= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor>& a,
                                  const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} ||
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} &&
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Add(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::vector<int64_t>& a_dims, const std::vector<int64_t>& b_dims) {
  auto fn = [] __device__(auto x, auto y) { return decltype(x){1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn, fn);
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Sub(x, y); });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::vector<int64_t>& a_dims, const std::vector<int64_t>& b_dims) {
  auto fn_a = [] __device__(auto x, auto y) { return decltype(x){1}; };
  auto fn_b = [] __device__(auto x, auto y) { return decltype(x){-1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn_a,
                        fn_b);
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Mul(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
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

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor>& a,
                                   const std::shared_ptr<Tensor>& b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Div(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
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
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ELEMENTWISE_KERNEL(kernel_name)       \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, true, false)

REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivBackward)

#undef REGISTER_CUDA_ELEMENTWISE_KERNEL
