#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/cuda/conv2d_winograd.cuh"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::Cast;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::ComputeSpatialBlocks;
using infini_train::common::cuda::DispatchIndexType;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kMaxSpatialBlocks;
using infini_train::common::cuda::kVecSize;
using infini_train::core::cuda::GetCudaStream;

// Cap temporary im2col/CNHW scratch at 128 MiB to bound peak VRAM on large
// batches while still allowing large merged-N cuBLAS GEMMs.
constexpr int64_t kMaxScratchBytes = 128LL * 1024 * 1024;
// Minimum HW for zero-copy strided-batched 1x1 pointwise GEMM when N > 1.
constexpr int64_t kMinZeroCopyPointwiseHW = 256;
// Minimum HW for low-precision (BF16/FP16) 8-aligned zero-copy 1x1 pointwise
// Tensor-Core GEMM when N > 1.
constexpr int64_t kMinZeroCopyLowPrecisionPointwiseHW = 64;
constexpr int kReduceStage1BlockSize = 256;
static_assert(kReduceStage1BlockSize % 32 == 0);
constexpr int kReduceStage1NumWarps = kReduceStage1BlockSize / 32;
constexpr int kReduceStage2BlockSize = kMaxSpatialBlocks;
// Winograd F(2x2, 3x3) gate: FP32 dense 3x3/s1/p1 convolutions with at least
// kMinWinogradChannels input and output channels on maps up to
// kMaxWinogradForwardHW (forward) / kMaxWinogradBackwardHW (dX, dW).
constexpr int64_t kMinWinogradChannels = 64;
constexpr int64_t kMaxWinogradForwardHW = 32;
constexpr int64_t kMaxWinogradBackwardHW = 16;

}  // namespace

// Chooses a balanced chunk batch size bounded both by kMaxScratchBytes and by
// INT_MAX / hw_out so cuBLAS int32 GEMM dimension p_cols = cur_n * hw_out
// cannot overflow. The balanced size is rounded up to a multiple of 4 when that
// still fits max_chunk; otherwise it is used as is.
int64_t ComputeChunkBatchSize(int64_t n, int64_t hw_out,
                              int64_t elems_per_sample, size_t elem_size) {
  const int64_t bytes_per_sample =
      elems_per_sample * static_cast<int64_t>(elem_size);
  const int64_t max_by_mem = std::max<int64_t>(
      1, kMaxScratchBytes / std::max<int64_t>(1, bytes_per_sample));
  const int64_t max_by_int = std::max<int64_t>(
      1, static_cast<int64_t>(std::numeric_limits<int>::max()) /
             std::max<int64_t>(1, hw_out));
  const int64_t max_chunk = std::min(n, std::min(max_by_mem, max_by_int));
  if (max_chunk >= n) {
    return n;
  }
  const int64_t num_chunks = (n + max_chunk - 1) / max_chunk;
  const int64_t balanced = (n + num_chunks - 1) / num_chunks;
  const int64_t aligned = ((balanced + 3) / 4) * 4;
  return (aligned <= max_chunk) ? aligned : balanced;
}

// Executes row-major GEMM via cuBLAS column-major identity:
//   C[M, N] = alpha * op(A)[M, K] * op(B)[K, N] + beta * C[M, N]
// maps to col-major:
//   C^T[N, M] = alpha * op(B)^T[N, K] * op(A)^T[K, M] + beta * C^T[N, M].
void RowMajorGemm(const Device &device, bool trans_a, bool trans_b, int64_t m,
                  int64_t n, int64_t k, const void *a, const void *b, void *c,
                  float alpha, float beta, DataType input_dtype,
                  DataType output_dtype, int64_t batch_count, int64_t stride_a,
                  int64_t stride_b, int64_t stride_c) {
  CHECK_LE(m, std::numeric_limits<int>::max());
  CHECK_LE(n, std::numeric_limits<int>::max());
  CHECK_LE(k, std::numeric_limits<int>::max());
  CHECK_LE(batch_count, std::numeric_limits<int>::max());

  const int lda_row = static_cast<int>(trans_a ? m : k);
  const int ldb_row = static_cast<int>(trans_b ? k : n);
  const int ldc_row = static_cast<int>(n);

  GemmParams params{
      .trans_a =
          trans_b ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
      .trans_b =
          trans_a ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
      .m = static_cast<int>(n),
      .n = static_cast<int>(m),
      .k = static_cast<int>(k),
      .A = b,
      .lda = ldb_row,
      .B = a,
      .ldb = lda_row,
      .C = c,
      .ldc = ldc_row,
      .alpha = alpha,
      .beta = beta,
      .batch_count = static_cast<int>(batch_count),
      .stride_a = batch_count > 1 ? static_cast<long long>(stride_b) : 0LL,
      .stride_b = batch_count > 1 ? static_cast<long long>(stride_a) : 0LL,
      .stride_c = batch_count > 1 ? static_cast<long long>(stride_c) : 0LL,
      .input_dtype = input_dtype,
      .output_dtype = output_dtype,
  };
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
}

void RowMajorGemm(const Device &device, bool trans_a, bool trans_b, int64_t m,
                  int64_t n, int64_t k, const void *a, const void *b, void *c,
                  float alpha, float beta, DataType dtype, int64_t batch_count,
                  int64_t stride_a, int64_t stride_b, int64_t stride_c) {
  RowMajorGemm(device, trans_a, trans_b, m, n, k, a, b, c, alpha, beta, dtype,
               dtype, batch_count, stride_a, stride_b, stride_c);
}

namespace {

struct Conv2dShape {
  int64_t n;
  int64_t c_in;
  int64_t h_in;
  int64_t w_in;
  int64_t c_out;
  int64_t c_in_g;
  int64_t k_h;
  int64_t k_w;
  int64_t c_out_g;
  int64_t h_out;
  int64_t w_out;
  int64_t hw_in;
  int64_t hw_out;
  int64_t k_size;
  bool is_unit_1x1;
  bool is_pointwise_1x1;
  bool is_depthwise;
};

Conv2dShape MakeConv2dShape(const std::vector<int64_t> &input_dims,
                            const std::vector<int64_t> &weight_dims,
                            int64_t h_out, int64_t w_out, int64_t stride_h,
                            int64_t stride_w, int64_t pad_h, int64_t pad_w,
                            int64_t groups) {
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t c_out = weight_dims[0];
  const int64_t c_in_g = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];
  const bool is_unit_1x1 = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                            stride_w == 1 && pad_h == 0 && pad_w == 0);
  return Conv2dShape{
      .n = input_dims[0],
      .c_in = c_in,
      .h_in = h_in,
      .w_in = w_in,
      .c_out = c_out,
      .c_in_g = c_in_g,
      .k_h = k_h,
      .k_w = k_w,
      .c_out_g = c_out / groups,
      .h_out = h_out,
      .w_out = w_out,
      .hw_in = h_in * w_in,
      .hw_out = h_out * w_out,
      .k_size = c_in_g * k_h * k_w,
      .is_unit_1x1 = is_unit_1x1,
      .is_pointwise_1x1 = (is_unit_1x1 && groups == 1),
      .is_depthwise = (groups == c_in && c_out == c_in),
  };
}

std::shared_ptr<Tensor> AlignDtype(const std::shared_ptr<Tensor> &tensor,
                                   DataType dtype) {
  return (tensor->Dtype() == dtype)
             ? tensor
             : std::make_shared<Tensor>(tensor->To(dtype));
}

// Parameter gradients of BF16/FP16 convolutions are produced in FP32 so scaled
// gradients never overflow FP16 and FP32 master weights need no extra cast.
DataType GradParamDtype(DataType dtype) {
  return (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
             ? DataType::kFLOAT32
             : dtype;
}

bool CanUseWinograd3x3(const Conv2dShape &shape, DataType dtype,
                       int64_t stride_h, int64_t stride_w, int64_t pad_h,
                       int64_t pad_w, int64_t groups, bool forward) {
  const int64_t max_hw =
      forward ? kMaxWinogradForwardHW : kMaxWinogradBackwardHW;
  return dtype == DataType::kFLOAT32 && groups == 1 && shape.k_h == 3 &&
         shape.k_w == 3 && stride_h == 1 && stride_w == 1 && pad_h == 1 &&
         pad_w == 1 && shape.c_in >= kMinWinogradChannels &&
         shape.c_out >= kMinWinogradChannels && shape.h_out <= max_hw &&
         shape.w_out <= max_hw;
}

Winograd3x3Shape ToWinogradShape(const Conv2dShape &shape) {
  return Winograd3x3Shape{
      .n = shape.n,
      .c_in = shape.c_in,
      .c_out = shape.c_out,
      .h = shape.h_out,
      .w = shape.w_out,
  };
}

struct Launch1D {
  dim3 grid;
  unsigned int block;
};

Launch1D MakeLaunch1D(int64_t total_elems) {
  const size_t total = static_cast<size_t>(total_elems);
  const size_t block_size = ChooseBlockSize(total);
  return Launch1D{
      .grid = ComputeGrid1D(total, block_size),
      .block = static_cast<unsigned int>(block_size),
  };
}

template <typename T>
bool CanUseZeroCopyPointwise(const Conv2dShape &shape) {
  if (!shape.is_pointwise_1x1) {
    return false;
  }
  if (shape.n == 1 || shape.hw_out >= kMinZeroCopyPointwiseHW) {
    return true;
  }
  if constexpr (sizeof(T) == 2) {
    return shape.hw_out >= kMinZeroCopyLowPrecisionPointwiseHW &&
           (shape.hw_out % 8 == 0) && (shape.c_in % 8 == 0) &&
           (shape.c_out % 8 == 0);
  }
  return false;
}

inline bool IsAlignedBytes(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0u;
}

struct ChunkedConvWorkspace {
  int64_t n_chunk = 1;
  std::optional<Tensor> scratch_buf;
  void *col_ptr = nullptr;
  void *cnhw_ptr = nullptr;
};

// im2col elements per sample: [C_in * Kh * Kw, HW_out].
int64_t ColElemsPerSample(const Conv2dShape &shape) {
  return shape.c_in * shape.k_h * shape.k_w * shape.hw_out;
}

// Samples per chunk of the general path, sized so the shared im2col [C_in*KhKw,
// cur_n*HW_out] + CNHW [C_out, cur_n*HW_out] scratch fits kMaxScratchBytes.
int64_t ChunkBatchSizeFor(const Conv2dShape &shape, size_t elem_size) {
  const int64_t cnhw_elems_per_sample =
      (shape.n > 1) ? (shape.c_out * shape.hw_out) : 0;
  return ComputeChunkBatchSize(shape.n, shape.hw_out,
                               ColElemsPerSample(shape) + cnhw_elems_per_sample,
                               elem_size);
}

ChunkedConvWorkspace AllocateChunkedWorkspace(const Conv2dShape &shape,
                                              const Device &device,
                                              size_t elem_size) {
  const int64_t n_chunk = ChunkBatchSizeFor(shape, elem_size);
  // For unit 1x1 convolutions with n_chunk == 1, NCHW [1, C, hw] and CNHW
  // [C, hw] are identical, so skip col_buf allocation altogether.
  const bool need_col = !(shape.is_unit_1x1 && n_chunk == 1);
  // When n_chunk == 1, NCHW [1, C, hw] and CNHW [C, hw] are identical, so skip
  // scratch allocation and layout transposes.
  const bool need_cnhw = (n_chunk > 1);

  const int64_t col_bytes = need_col ? (ColElemsPerSample(shape) * n_chunk *
                                        static_cast<int64_t>(elem_size))
                                     : 0;
  const int64_t cnhw_bytes = need_cnhw ? (shape.c_out * n_chunk * shape.hw_out *
                                          static_cast<int64_t>(elem_size))
                                       : 0;
  constexpr int64_t kAlign = 256;
  const int64_t cnhw_offset =
      need_col ? ((col_bytes + kAlign - 1) / kAlign) * kAlign : 0;
  const int64_t total_bytes =
      need_cnhw ? (cnhw_offset + cnhw_bytes) : col_bytes;

  std::optional<Tensor> scratch_buf;
  void *col_ptr = nullptr;
  void *cnhw_ptr = nullptr;
  if (total_bytes > 0) {
    scratch_buf.emplace(std::vector<int64_t>{total_bytes}, DataType::kUINT8,
                        device);
    auto *base = static_cast<uint8_t *>(scratch_buf->DataPtr());
    if (need_col) {
      col_ptr = base;
    }
    if (need_cnhw) {
      cnhw_ptr = base + cnhw_offset;
    }
  }
  return ChunkedConvWorkspace{
      .n_chunk = n_chunk,
      .scratch_buf = std::move(scratch_buf),
      .col_ptr = col_ptr,
      .cnhw_ptr = cnhw_ptr,
  };
}

__device__ __forceinline__ float WarpReduceSumFloat(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

template <int kBlockSize>
__device__ __forceinline__ double BlockReduceSumFloatToDouble(
    float val, float *warp_smem) {
  static_assert(kBlockSize % 32 == 0);
  constexpr int kNumWarps = kBlockSize / 32;
  val = WarpReduceSumFloat(val);
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  if (lane_id == 0) {
    warp_smem[warp_id] = val;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double sum = 0.0;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      sum += static_cast<double>(warp_smem[w]);
    }
    return sum;
  }
  return 0.0;
}

template <typename T, typename IndexT, int VecSize>
__global__ void AddBiasNCHWKernel(T *__restrict__ output,
                                  const T *__restrict__ bias, IndexT total_vecs,
                                  IndexT c_out, IndexT hw_vec) {
  using VecT = AlignedVector<T, VecSize>;
  auto *out_vecs = reinterpret_cast<VecT *>(output);
  const IndexT stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += stride) {
    const IndexT oc = (vid / hw_vec) % c_out;
    const float b = Cast<float>(bias[oc]);
    VecT v = out_vecs[vid];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      v.val[i] = Cast<T>(Cast<float>(v.val[i]) + b);
    }
    out_vecs[vid] = v;
  }
}

// Transposes a batch chunk from NCHW [cur_n, C, hw] to CNHW [C, cur_n * hw].
// Innermost `s` in [0, hw) is unit-stride in both layouts for full coalescing.
template <typename T, typename IndexT, int VecSize>
__global__ void NCHWToCNHWKernel(const T *__restrict__ src, T *__restrict__ dst,
                                 IndexT cur_n, IndexT c, IndexT hw_vec) {
  using VecT = AlignedVector<T, VecSize>;
  const auto *src_vecs = reinterpret_cast<const VecT *>(src);
  auto *dst_vecs = reinterpret_cast<VecT *>(dst);
  const IndexT p_cols_vec = cur_n * hw_vec;
  const IndexT total_vecs = c * p_cols_vec;
  const IndexT stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += stride) {
    const IndexT ch = vid / p_cols_vec;
    const IndexT p = vid % p_cols_vec;
    const IndexT bi = p / hw_vec;
    const IndexT sv = p % hw_vec;
    dst_vecs[vid] = src_vecs[(bi * c + ch) * hw_vec + sv];
  }
}

// Transposes CNHW [C, cur_n * hw] to NCHW [cur_n, C, hw] with optional fused
// per-channel bias addition.
template <typename T, typename IndexT, int VecSize>
__global__ void CNHWToNCHWWithBiasKernel(const T *__restrict__ src,
                                         const T *__restrict__ bias,
                                         T *__restrict__ dst, IndexT cur_n,
                                         IndexT c, IndexT hw_vec) {
  using VecT = AlignedVector<T, VecSize>;
  const auto *src_vecs = reinterpret_cast<const VecT *>(src);
  auto *dst_vecs = reinterpret_cast<VecT *>(dst);
  const IndexT p_cols_vec = cur_n * hw_vec;
  const IndexT total_vecs = c * p_cols_vec;
  const IndexT stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += stride) {
    const IndexT ch = vid / p_cols_vec;
    const IndexT p = vid % p_cols_vec;
    const IndexT bi = p / hw_vec;
    const IndexT sv = p % hw_vec;
    VecT v = src_vecs[vid];
    if (bias != nullptr) {
      const float b = Cast<float>(bias[ch]);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        v.val[i] = Cast<T>(Cast<float>(v.val[i]) + b);
      }
    }
    dst_vecs[(bi * c + ch) * hw_vec + sv] = v;
  }
}

// Builds merged-N im2col matrix of shape [c_in * k_h * k_w, cur_n * h_out *
// w_out]. Each thread owns one (ic, bi, oh, ow) and writes k_h * k_w rows with
// unit-stride coalesced stores across p. For grouped convolutions, this
// naturally partitions into `groups` contiguous blocks of shape
// [(c_in / groups) * k_h * k_w, cur_n * hw_out].
template <typename T, typename IndexT, bool kKernel3x3>
__global__ void Im2ColMergedNKernel(const T *__restrict__ input,
                                    T *__restrict__ col, IndexT cur_n,
                                    IndexT c_in, IndexT h_in, IndexT w_in,
                                    IndexT k_h, IndexT k_w, IndexT stride_h,
                                    IndexT stride_w, IndexT pad_h, IndexT pad_w,
                                    IndexT h_out, IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT p_cols = cur_n * hw_out;
  const IndexT k_hw = kKernel3x3 ? static_cast<IndexT>(9) : (k_h * k_w);
  const IndexT total = c_in * p_cols;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  const T zero = Cast<T>(0.0f);

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT ic = idx / p_cols;
    const IndexT p = idx % p_cols;
    const IndexT bi = p / hw_out;
    const IndexT s = p % hw_out;
    const IndexT oh = s / w_out;
    const IndexT ow = s % w_out;

    const T *x_plane = input + (bi * c_in + ic) * hw_in;
    T *dst_base = col + ic * k_hw * p_cols + p;
    const IndexT ih0 = oh * stride_h - pad_h;
    const IndexT iw0 = ow * stride_w - pad_w;

    if constexpr (kKernel3x3) {
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const IndexT ih = ih0 + kh;
        const IndexT r_base = static_cast<IndexT>(kh) * 3;
        if (ih >= 0 && ih < h_in) {
          const T *x_row = x_plane + ih * w_in;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const IndexT iw = iw0 + kw;
            dst_base[(r_base + kw) * p_cols] =
                (iw >= 0 && iw < w_in) ? x_row[iw] : zero;
          }
        } else {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            dst_base[(r_base + kw) * p_cols] = zero;
          }
        }
      }
    } else {
      IndexT r = 0;
      for (IndexT kh = 0; kh < k_h; ++kh) {
        const IndexT ih = ih0 + kh;
        if (ih >= 0 && ih < h_in) {
          const T *x_row = x_plane + ih * w_in;
          for (IndexT kw = 0; kw < k_w; ++kw, ++r) {
            const IndexT iw = iw0 + kw;
            dst_base[r * p_cols] = (iw >= 0 && iw < w_in) ? x_row[iw] : zero;
          }
        } else {
          for (IndexT kw = 0; kw < k_w; ++kw, ++r) {
            dst_base[r * p_cols] = zero;
          }
        }
      }
    }
  }
}

// Vectorized 3x3 stride-1 pad-1 merged-N im2col for 16-bit types (BF16/FP16).
// Each thread loads one aligned VecT center plus two halo scalars per kh row
// and emits 3 shifted aligned VecT stores (0-ULP bitwise identical to scalar).
template <typename T, typename IndexT, int VecSize>
__global__ void Im2ColMergedN3x3S1P1VecKernel(const T *__restrict__ input,
                                              T *__restrict__ col, IndexT cur_n,
                                              IndexT c_in, IndexT h_in,
                                              IndexT w_in) {
  using VecT = AlignedVector<T, VecSize>;
  const IndexT hw_in = h_in * w_in;
  const IndexT w_vec = w_in / VecSize;
  const IndexT hw_vec = h_in * w_vec;
  const IndexT p_cols_vec = cur_n * hw_vec;
  const IndexT work_vecs = c_in * p_cols_vec;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  auto *col_vecs = reinterpret_cast<VecT *>(col);
  const T zero = Cast<T>(0.0f);
  VecT zero_vec;
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    zero_vec.val[i] = zero;
  }

  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < work_vecs; vid += grid_stride) {
    const IndexT ic = vid / p_cols_vec;
    const IndexT p_v = vid % p_cols_vec;
    const IndexT bi = p_v / hw_vec;
    const IndexT s_v = p_v % hw_vec;
    const IndexT oh = s_v / w_vec;
    const IndexT ow_v = s_v % w_vec;
    const IndexT ow0 = ow_v * VecSize;

    const T *x_plane = input + (bi * c_in + ic) * hw_in;
    const IndexT dst_base = ic * static_cast<IndexT>(9) * p_cols_vec + p_v;

#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const IndexT ih = oh + kh - 1;
      const IndexT r_base = static_cast<IndexT>(kh) * 3;
      if (ih >= 0 && ih < h_in) {
        const T *x_row = x_plane + ih * w_in;
        const VecT center = *reinterpret_cast<const VecT *>(x_row + ow0);
        const T left = (ow0 > 0) ? x_row[ow0 - 1] : zero;
        const T right = (ow0 + VecSize < w_in) ? x_row[ow0 + VecSize] : zero;
        VecT v_kw0;
        v_kw0.val[0] = left;
#pragma unroll
        for (int i = 1; i < VecSize; ++i) {
          v_kw0.val[i] = center.val[i - 1];
        }
        VecT v_kw2;
#pragma unroll
        for (int i = 0; i < VecSize - 1; ++i) {
          v_kw2.val[i] = center.val[i + 1];
        }
        v_kw2.val[VecSize - 1] = right;
        col_vecs[dst_base + (r_base + 0) * p_cols_vec] = v_kw0;
        col_vecs[dst_base + (r_base + 1) * p_cols_vec] = center;
        col_vecs[dst_base + (r_base + 2) * p_cols_vec] = v_kw2;
      } else {
        col_vecs[dst_base + (r_base + 0) * p_cols_vec] = zero_vec;
        col_vecs[dst_base + (r_base + 1) * p_cols_vec] = zero_vec;
        col_vecs[dst_base + (r_base + 2) * p_cols_vec] = zero_vec;
      }
    }
  }
}

// Gather-style deterministic col2im for merged-N layout [c_in * k_h * k_w,
// cur_n * hw_out] -> NCHW [cur_n, c_in, h_in, w_in]. Each thread owns one
// unique input pixel and accumulates over covering outputs without atomics.
template <typename T, typename IndexT, bool kStride1>
__global__ void Col2ImMergedNGatherKernel(
    const T *__restrict__ dcol, T *__restrict__ grad_input, IndexT cur_n,
    IndexT c_in, IndexT h_in, IndexT w_in, IndexT k_h, IndexT k_w,
    IndexT stride_h, IndexT stride_w, IndexT pad_h, IndexT pad_w, IndexT h_out,
    IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT p_cols = cur_n * hw_out;
  const IndexT total = cur_n * c_in * hw_in;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT iw = idx % w_in;
    const IndexT tmp1 = idx / w_in;
    const IndexT ih = tmp1 % h_in;
    const IndexT tmp2 = tmp1 / h_in;
    const IndexT ic = tmp2 % c_in;
    const IndexT bi = tmp2 / c_in;

    const IndexT h_p = ih + pad_h;
    const IndexT w_p = iw + pad_w;
    IndexT oh_start = 0;
    IndexT oh_end_raw = 0;
    IndexT ow_start = 0;
    IndexT ow_end_raw = 0;
    if constexpr (kStride1) {
      oh_start = (h_p < k_h) ? static_cast<IndexT>(0) : (h_p - k_h + 1);
      oh_end_raw = h_p + 1;
      ow_start = (w_p < k_w) ? static_cast<IndexT>(0) : (w_p - k_w + 1);
      ow_end_raw = w_p + 1;
    } else {
      oh_start =
          (h_p < k_h) ? static_cast<IndexT>(0) : (h_p - k_h) / stride_h + 1;
      oh_end_raw = h_p / stride_h + 1;
      ow_start =
          (w_p < k_w) ? static_cast<IndexT>(0) : (w_p - k_w) / stride_w + 1;
      ow_end_raw = w_p / stride_w + 1;
    }
    const IndexT oh_end = (oh_end_raw < h_out) ? oh_end_raw : h_out;
    const IndexT ow_end = (ow_end_raw < w_out) ? ow_end_raw : w_out;

    const IndexT base_col = bi * hw_out;
    float acc = 0.0f;
    for (IndexT oh = oh_start; oh < oh_end; ++oh) {
      const IndexT kh = kStride1 ? (h_p - oh) : (h_p - oh * stride_h);
      const IndexT row_h = (ic * k_h + kh) * k_w;
      const IndexT col_h = base_col + oh * w_out;
      for (IndexT ow = ow_start; ow < ow_end; ++ow) {
        const IndexT kw = kStride1 ? (w_p - ow) : (w_p - ow * stride_w);
        acc += Cast<float>(dcol[(row_h + kw) * p_cols + col_h + ow]);
      }
    }
    grad_input[idx] = Cast<T>(acc);
  }
}

// Vectorized 3x3 stride-1 pad-1 gather col2im: each thread owns VecSize
// contiguous iw outputs and accumulates covering (oh, ow) in strictly ascending
// order (0-ULP bitwise identical to Col2ImMergedNGatherKernel).
template <typename T, typename IndexT, int VecSize>
__global__ void Col2ImMergedNGather3x3S1P1VecKernel(const T *__restrict__ dcol,
                                                    T *__restrict__ grad_input,
                                                    IndexT cur_n, IndexT c_in,
                                                    IndexT h_in, IndexT w_in) {
  using VecT = AlignedVector<T, VecSize>;
  const IndexT hw_in = h_in * w_in;
  const IndexT p_cols = cur_n * hw_in;
  const IndexT w_vec = w_in / VecSize;
  const IndexT total_vecs = cur_n * c_in * h_in * w_vec;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  auto *dx_vecs = reinterpret_cast<VecT *>(grad_input);

  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    const IndexT iw_v = vid % w_vec;
    const IndexT iw0 = iw_v * VecSize;
    const IndexT tmp1 = vid / w_vec;
    const IndexT ih = tmp1 % h_in;
    const IndexT tmp2 = tmp1 / h_in;
    const IndexT ic = tmp2 % c_in;
    const IndexT bi = tmp2 / c_in;

    const IndexT base_col = bi * hw_in;
    const bool has_left = (iw0 > 0);
    const bool has_right = (iw0 + VecSize < w_in);

    float acc[VecSize];
#pragma unroll
    for (int v = 0; v < VecSize; ++v) {
      acc[v] = 0.0f;
    }

#pragma unroll
    for (int dr = -1; dr <= 1; ++dr) {
      const IndexT oh = ih + dr;
      if (oh >= 0 && oh < h_in) {
        const IndexT kh = 1 - dr;
        const IndexT row_h = (ic * 3 + kh) * 3;
        const IndexT col_base = base_col + oh * w_in + iw0;
        const T *row_kw2 = dcol + (row_h + 2) * p_cols + col_base;
        const T *row_kw1 = dcol + (row_h + 1) * p_cols + col_base;
        const T *row_kw0 = dcol + (row_h + 0) * p_cols + col_base;

        const VecT v_kw2 = *reinterpret_cast<const VecT *>(row_kw2);
        const VecT v_kw1 = *reinterpret_cast<const VecT *>(row_kw1);
        const VecT v_kw0 = *reinterpret_cast<const VecT *>(row_kw0);
        const float left_kw2 = has_left ? Cast<float>(row_kw2[-1]) : 0.0f;
        const float right_kw0 =
            has_right ? Cast<float>(row_kw0[VecSize]) : 0.0f;

#pragma unroll
        for (int v = 0; v < VecSize; ++v) {
          if (v == 0) {
            if (has_left) {
              acc[0] += left_kw2;
            }
          } else {
            acc[v] += Cast<float>(v_kw2.val[v - 1]);
          }
          acc[v] += Cast<float>(v_kw1.val[v]);
          if (v < VecSize - 1) {
            acc[v] += Cast<float>(v_kw0.val[v + 1]);
          } else if (has_right) {
            acc[v] += right_kw0;
          }
        }
      }
    }

    VecT out_v;
#pragma unroll
    for (int v = 0; v < VecSize; ++v) {
      out_v.val[v] = Cast<T>(acc[v]);
    }
    dx_vecs[vid] = out_v;
  }
}

// 0-ULP 2x2-quad gather col2im for 3x3 stride-2 pad-1 with h_in == 2*h_out and
// w_in == 2*w_out: eliminates runtime integer divisions and emits aligned
// 2-element row stores while preserving strictly ascending (oh', ow') order.
template <typename T, typename IndexT>
__global__ void Col2ImMergedNGather3x3S2P1QuadKernel(
    const T *__restrict__ dcol, T *__restrict__ grad_input, IndexT cur_n,
    IndexT c_in, IndexT h_in, IndexT w_in, IndexT h_out, IndexT w_out) {
  using Vec2 = AlignedVector<T, 2>;
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT p_cols = cur_n * hw_out;
  const IndexT total_quads = cur_n * c_in * hw_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT qid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       qid < total_quads; qid += grid_stride) {
    const IndexT ow = qid % w_out;
    const IndexT tmp1 = qid / w_out;
    const IndexT oh = tmp1 % h_out;
    const IndexT tmp2 = tmp1 / h_out;
    const IndexT ic = tmp2 % c_in;
    const IndexT bi = tmp2 / c_in;

    const IndexT row_base = ic * 9;
    const IndexT col_base = bi * hw_out + oh * w_out + ow;
    const bool has_r = (ow + 1 < w_out);
    const bool has_d = (oh + 1 < h_out);

    const float q00 = Cast<float>(dcol[(row_base + 4) * p_cols + col_base]);

    float q01 = Cast<float>(dcol[(row_base + 5) * p_cols + col_base]);
    if (has_r) {
      q01 += Cast<float>(dcol[(row_base + 3) * p_cols + col_base + 1]);
    }

    float q10 = Cast<float>(dcol[(row_base + 7) * p_cols + col_base]);
    if (has_d) {
      q10 += Cast<float>(dcol[(row_base + 1) * p_cols + col_base + w_out]);
    }

    float q11 = Cast<float>(dcol[(row_base + 8) * p_cols + col_base]);
    if (has_r) {
      q11 += Cast<float>(dcol[(row_base + 6) * p_cols + col_base + 1]);
    }
    if (has_d) {
      q11 += Cast<float>(dcol[(row_base + 2) * p_cols + col_base + w_out]);
      if (has_r) {
        q11 +=
            Cast<float>(dcol[(row_base + 0) * p_cols + col_base + w_out + 1]);
      }
    }

    T *dx_plane = grad_input + (bi * c_in + ic) * hw_in;
    const IndexT ih0 = oh << 1;
    const IndexT iw0 = ow << 1;
    Vec2 row0;
    row0.val[0] = Cast<T>(q00);
    row0.val[1] = Cast<T>(q01);
    *reinterpret_cast<Vec2 *>(dx_plane + ih0 * w_in + iw0) = row0;

    Vec2 row1;
    row1.val[0] = Cast<T>(q10);
    row1.val[1] = Cast<T>(q11);
    *reinterpret_cast<Vec2 *>(dx_plane + (ih0 + 1) * w_in + iw0) = row1;
  }
}

// Coalesced shared-memory batched 2D transpose [groups, rows, cols] ->
// [groups, cols, rows].
template <typename OutT>
__global__ void BatchedTranspose2DKernel(const OutT *__restrict__ src,
                                         OutT *__restrict__ dst, int64_t rows,
                                         int64_t cols) {
  __shared__ OutT tile[16][17];
  const int64_t g = static_cast<int64_t>(blockIdx.z);
  const int64_t in_col =
      static_cast<int64_t>(blockIdx.x) * 16 + static_cast<int64_t>(threadIdx.x);
  const int64_t in_row =
      static_cast<int64_t>(blockIdx.y) * 16 + static_cast<int64_t>(threadIdx.y);
  const OutT *src_g = src + g * rows * cols;
  OutT *dst_g = dst + g * rows * cols;
  if (in_row < rows && in_col < cols) {
    tile[threadIdx.y][threadIdx.x] = src_g[in_row * cols + in_col];
  }
  __syncthreads();
  const int64_t out_col =
      static_cast<int64_t>(blockIdx.y) * 16 + static_cast<int64_t>(threadIdx.x);
  const int64_t out_row =
      static_cast<int64_t>(blockIdx.x) * 16 + static_cast<int64_t>(threadIdx.y);
  if (out_row < cols && out_col < rows) {
    dst_g[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y];
  }
}

// Shared-memory tiled 3x3 stride-1 depthwise forward kernel.
// Caches a (kTileH + 2) x (kTileW + 2) float halo tile per plane so each input
// pixel is read and converted once instead of up to 9 times.
template <typename T, int kTileH, int kTileW, int kPlanesPerBlock>
__global__ void DepthwiseConv2dForward3x3Stride1TiledKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t nc_total, int c,
    int h_in, int w_in, int pad_h, int pad_w, int h_out, int w_out) {
  constexpr int kSmemH = kTileH + 2;
  constexpr int kSmemW = kTileW + 2;
  constexpr int kTileThreads = kTileH * kTileW;
  constexpr int kSmemElems = kSmemH * kSmemW;

  __shared__ float smem[kPlanesPerBlock][kSmemH][kSmemW];

  const int64_t nc =
      static_cast<int64_t>(blockIdx.x) * kPlanesPerBlock + threadIdx.z;
  const int tile_oh0 = static_cast<int>(blockIdx.z) * kTileH;
  const int tile_ow0 = static_cast<int>(blockIdx.y) * kTileW;
  const int tile_ih0 = tile_oh0 - pad_h;
  const int tile_iw0 = tile_ow0 - pad_w;
  const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
  const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;

  if (nc < nc_total) {
    const T *x_plane = input + nc * hw_in;
    const int tid_2d = static_cast<int>(threadIdx.y) * kTileW + threadIdx.x;
    for (int s_idx = tid_2d; s_idx < kSmemElems; s_idx += kTileThreads) {
      const int sh = s_idx / kSmemW;
      const int sw = s_idx % kSmemW;
      const int ih = tile_ih0 + sh;
      const int iw = tile_iw0 + sw;
      float val = 0.0f;
      if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
        val = Cast<float>(x_plane[ih * w_in + iw]);
      }
      smem[threadIdx.z][sh][sw] = val;
    }
  }
  __syncthreads();

  const int oh = tile_oh0 + static_cast<int>(threadIdx.y);
  const int ow = tile_ow0 + static_cast<int>(threadIdx.x);
  if (nc < nc_total && oh < h_out && ow < w_out) {
    const int ch = static_cast<int>(nc % c);
    const T *w_plane = weight + static_cast<int64_t>(ch) * 9;
    float acc = (bias != nullptr) ? Cast<float>(bias[ch]) : 0.0f;
    const int ty = static_cast<int>(threadIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc += smem[threadIdx.z][ty + kh][tx + kw] *
               Cast<float>(w_plane[kh * 3 + kw]);
      }
    }
    output[nc * hw_out + oh * w_out + ow] = Cast<T>(acc);
  }
}

// Unrolled 3x3 stride-2 depthwise forward fast-path with IndexT indexing.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dForward3x3Stride2Kernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, IndexT n, IndexT c,
    IndexT h_in, IndexT w_in, IndexT pad_h, IndexT pad_w, IndexT h_out,
    IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT total = n * c * hw_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT ow = idx % w_out;
    const IndexT tmp1 = idx / w_out;
    const IndexT oh = tmp1 % h_out;
    const IndexT nc = tmp1 / h_out;
    const IndexT ch = nc % c;

    const T *x_plane = input + nc * hw_in;
    const T *w_plane = weight + ch * 9;
    const IndexT ih_base = (oh << 1) - pad_h;
    const IndexT iw_base = (ow << 1) - pad_w;

    float acc = (bias != nullptr) ? Cast<float>(bias[ch]) : 0.0f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const IndexT ih = ih_base + kh;
      if (ih >= 0 && ih < h_in) {
        const T *x_row = x_plane + ih * w_in;
        const T *w_row = w_plane + kh * 3;
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const IndexT iw = iw_base + kw;
          if (iw >= 0 && iw < w_in) {
            acc += Cast<float>(x_row[iw]) * Cast<float>(w_row[kw]);
          }
        }
      }
    }
    output[idx] = Cast<T>(acc);
  }
}

// Dedicated fused depthwise forward kernel targeting channel-multiplier == 1
// (groups == c_in == c_out); multiplier > 1 falls through to grouped GEMM.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, IndexT n, IndexT c,
    IndexT h_in, IndexT w_in, IndexT k_h, IndexT k_w, IndexT stride_h,
    IndexT stride_w, IndexT pad_h, IndexT pad_w, IndexT h_out, IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT total = n * c * hw_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT ow = idx % w_out;
    const IndexT tmp1 = idx / w_out;
    const IndexT oh = tmp1 % h_out;
    const IndexT tmp2 = tmp1 / h_out;
    const IndexT ch = tmp2 % c;
    const IndexT bi = tmp2 / c;

    const T *x_plane = input + (bi * c + ch) * hw_in;
    const T *w_plane = weight + ch * k_h * k_w;
    const IndexT ih_base = oh * stride_h - pad_h;
    const IndexT iw_base = ow * stride_w - pad_w;

    float acc = (bias != nullptr) ? Cast<float>(bias[ch]) : 0.0f;
    for (IndexT kh = 0; kh < k_h; ++kh) {
      const IndexT ih = ih_base + kh;
      if (ih < 0 || ih >= h_in) {
        continue;
      }
      const T *x_row = x_plane + ih * w_in;
      const T *w_row = w_plane + kh * k_w;
      for (IndexT kw = 0; kw < k_w; ++kw) {
        const IndexT iw = iw_base + kw;
        if (iw >= 0 && iw < w_in) {
          acc += Cast<float>(x_row[iw]) * Cast<float>(w_row[kw]);
        }
      }
    }
    output[idx] = Cast<T>(acc);
  }
}

// Shared-memory tiled 3x3 stride-1 deterministic gather depthwise
// backward-input kernel (zero atomics).
template <typename T, int kTileH, int kTileW, int kPlanesPerBlock>
__global__ void DepthwiseConv2dBackwardInput3x3Stride1TiledKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, int64_t nc_total, int c, int h_in, int w_in,
    int pad_h, int pad_w, int h_out, int w_out) {
  constexpr int kSmemH = kTileH + 2;
  constexpr int kSmemW = kTileW + 2;
  constexpr int kTileThreads = kTileH * kTileW;
  constexpr int kSmemElems = kSmemH * kSmemW;

  __shared__ float smem[kPlanesPerBlock][kSmemH][kSmemW];

  const int64_t nc =
      static_cast<int64_t>(blockIdx.x) * kPlanesPerBlock + threadIdx.z;
  const int tile_ih0 = static_cast<int>(blockIdx.z) * kTileH;
  const int tile_iw0 = static_cast<int>(blockIdx.y) * kTileW;
  // Output position (oh, ow) covers input (ih, iw) via oh = ih + pad_h - kh
  // for kh in {0, 1, 2}, spanning [tile_ih0 + pad_h - 2, tile_ih0 + pad_h +
  // kTileH - 1].
  const int tile_oh0 = tile_ih0 + pad_h - 2;
  const int tile_ow0 = tile_iw0 + pad_w - 2;
  const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
  const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;

  if (nc < nc_total) {
    const T *dy_plane = grad_output + nc * hw_out;
    const int tid_2d = static_cast<int>(threadIdx.y) * kTileW + threadIdx.x;
    for (int s_idx = tid_2d; s_idx < kSmemElems; s_idx += kTileThreads) {
      const int sh = s_idx / kSmemW;
      const int sw = s_idx % kSmemW;
      const int oh = tile_oh0 + sh;
      const int ow = tile_ow0 + sw;
      float val = 0.0f;
      if (oh >= 0 && oh < h_out && ow >= 0 && ow < w_out) {
        val = Cast<float>(dy_plane[oh * w_out + ow]);
      }
      smem[threadIdx.z][sh][sw] = val;
    }
  }
  __syncthreads();

  const int ih = tile_ih0 + static_cast<int>(threadIdx.y);
  const int iw = tile_iw0 + static_cast<int>(threadIdx.x);
  if (nc < nc_total && ih < h_in && iw < w_in) {
    const int ch = static_cast<int>(nc % c);
    const T *w_plane = weight + static_cast<int64_t>(ch) * 9;
    float acc = 0.0f;
    const int ty = static_cast<int>(threadIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      const int kh = 2 - r;
#pragma unroll
      for (int c_k = 0; c_k < 3; ++c_k) {
        const int kw = 2 - c_k;
        acc += smem[threadIdx.z][ty + r][tx + c_k] *
               Cast<float>(w_plane[kh * 3 + kw]);
      }
    }
    grad_input[nc * hw_in + ih * w_in + iw] = Cast<T>(acc);
  }
}

// 2x2-quad 3x3 stride-2 pad-1 depthwise backward-input fast path when
// h_in == 2 * h_out and w_in == 2 * w_out. Each thread owns one output
// coordinate (nc, oh, ow), computes its 2x2 input quad in ascending (oh, ow)
// order (0-ULP identical to scalar gather), and writes two aligned Vec2 stores.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dBackwardInput3x3Stride2QuadKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, IndexT n, IndexT c, IndexT h_in, IndexT w_in,
    IndexT h_out, IndexT w_out) {
  using Vec2 = AlignedVector<T, 2>;
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT total_out = n * c * hw_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_out; idx += grid_stride) {
    const IndexT ow = idx % w_out;
    const IndexT tmp1 = idx / w_out;
    const IndexT oh = tmp1 % h_out;
    const IndexT nc = tmp1 / h_out;
    const IndexT ch = nc % c;

    const T *dy_plane = grad_output + nc * hw_out;
    const T *w_plane = weight + ch * 9;
    T *dx_plane = grad_input + nc * hw_in;

    const float w0 = Cast<float>(w_plane[0]);
    const float w1 = Cast<float>(w_plane[1]);
    const float w2 = Cast<float>(w_plane[2]);
    const float w3 = Cast<float>(w_plane[3]);
    const float w4 = Cast<float>(w_plane[4]);
    const float w5 = Cast<float>(w_plane[5]);
    const float w6 = Cast<float>(w_plane[6]);
    const float w7 = Cast<float>(w_plane[7]);
    const float w8 = Cast<float>(w_plane[8]);

    const bool has_right = (ow + 1 < w_out);
    const bool has_down = (oh + 1 < h_out);
    const IndexT dy_off = oh * w_out + ow;
    const float d00 = Cast<float>(dy_plane[dy_off]);
    const float d01 = has_right ? Cast<float>(dy_plane[dy_off + 1]) : 0.0f;
    const float d10 = has_down ? Cast<float>(dy_plane[dy_off + w_out]) : 0.0f;
    const float d11 = (has_down && has_right)
                          ? Cast<float>(dy_plane[dy_off + w_out + 1])
                          : 0.0f;

    float q00 = 0.0f;
    q00 += d00 * w4;

    float q01 = 0.0f;
    q01 += d00 * w5;
    if (has_right) {
      q01 += d01 * w3;
    }

    float q10 = 0.0f;
    q10 += d00 * w7;
    if (has_down) {
      q10 += d10 * w1;
    }

    float q11 = 0.0f;
    q11 += d00 * w8;
    if (has_right) {
      q11 += d01 * w6;
    }
    if (has_down) {
      q11 += d10 * w2;
      if (has_right) {
        q11 += d11 * w0;
      }
    }

    const IndexT ih0 = oh << 1;
    const IndexT iw0 = ow << 1;
    const Vec2 row0{{Cast<T>(q00), Cast<T>(q01)}};
    const Vec2 row1{{Cast<T>(q10), Cast<T>(q11)}};
    *reinterpret_cast<Vec2 *>(dx_plane + ih0 * w_in + iw0) = row0;
    *reinterpret_cast<Vec2 *>(dx_plane + (ih0 + 1) * w_in + iw0) = row1;
  }
}

// Unrolled 3x3 stride-2 deterministic gather depthwise backward-input kernel.
// For k=3, stride=2, each input pixel is covered by at most 2x2 output pixels.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dBackwardInput3x3Stride2Kernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, IndexT n, IndexT c, IndexT h_in, IndexT w_in,
    IndexT pad_h, IndexT pad_w, IndexT h_out, IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT total = n * c * hw_in;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT iw = idx % w_in;
    const IndexT tmp1 = idx / w_in;
    const IndexT ih = tmp1 % h_in;
    const IndexT nc = tmp1 / h_in;
    const IndexT ch = nc % c;

    const T *dy_plane = grad_output + nc * hw_out;
    const T *w_plane = weight + ch * 9;

    const IndexT h_p = ih + pad_h;
    const IndexT w_p = iw + pad_w;
    const IndexT oh_start = (h_p < 3) ? 0 : ((h_p - 3) >> 1) + 1;
    const IndexT oh_end_raw = (h_p >> 1) + 1;
    const IndexT oh_end = (oh_end_raw < h_out) ? oh_end_raw : h_out;
    const IndexT ow_start = (w_p < 3) ? 0 : ((w_p - 3) >> 1) + 1;
    const IndexT ow_end_raw = (w_p >> 1) + 1;
    const IndexT ow_end = (ow_end_raw < w_out) ? ow_end_raw : w_out;

    float acc = 0.0f;
#pragma unroll
    for (int di = 0; di < 2; ++di) {
      const IndexT oh = oh_start + di;
      if (oh < oh_end) {
        const IndexT kh = h_p - (oh << 1);
        const T *dy_row = dy_plane + oh * w_out;
        const T *w_row = w_plane + kh * 3;
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) {
          const IndexT ow = ow_start + dj;
          if (ow < ow_end) {
            const IndexT kw = w_p - (ow << 1);
            acc += Cast<float>(dy_row[ow]) * Cast<float>(w_row[kw]);
          }
        }
      }
    }
    grad_input[idx] = Cast<T>(acc);
  }
}

// Gather-style deterministic depthwise backward-input kernel (without atomics).
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, IndexT n, IndexT c, IndexT h_in, IndexT w_in,
    IndexT k_h, IndexT k_w, IndexT stride_h, IndexT stride_w, IndexT pad_h,
    IndexT pad_w, IndexT h_out, IndexT w_out) {
  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT total = n * c * hw_in;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const IndexT iw = idx % w_in;
    const IndexT tmp1 = idx / w_in;
    const IndexT ih = tmp1 % h_in;
    const IndexT tmp2 = tmp1 / h_in;
    const IndexT ch = tmp2 % c;
    const IndexT bi = tmp2 / c;

    const T *dy_plane = grad_output + (bi * c + ch) * hw_out;
    const T *w_plane = weight + ch * k_h * k_w;

    const IndexT h_p = ih + pad_h;
    const IndexT w_p = iw + pad_w;
    const IndexT oh_start = (h_p < k_h) ? 0 : (h_p - k_h) / stride_h + 1;
    const IndexT oh_end_raw = h_p / stride_h + 1;
    const IndexT oh_end = (oh_end_raw < h_out) ? oh_end_raw : h_out;
    const IndexT ow_start = (w_p < k_w) ? 0 : (w_p - k_w) / stride_w + 1;
    const IndexT ow_end_raw = w_p / stride_w + 1;
    const IndexT ow_end = (ow_end_raw < w_out) ? ow_end_raw : w_out;

    float acc = 0.0f;
    for (IndexT oh = oh_start; oh < oh_end; ++oh) {
      const IndexT kh = h_p - oh * stride_h;
      const T *dy_row = dy_plane + oh * w_out;
      const T *w_row = w_plane + kh * k_w;
      for (IndexT ow = ow_start; ow < ow_end; ++ow) {
        const IndexT kw = w_p - ow * stride_w;
        acc += Cast<float>(dy_row[ow]) * Cast<float>(w_row[kw]);
      }
    }
    grad_input[idx] = Cast<T>(acc);
  }
}

// Fused 3x3 2D-grid Stage 1 depthwise backward-weight reduction:
//   grid = (c, spatial_blocks), block = 256.
// Loads each grad_output pixel once and accumulates all 9 kernel weights in
// registers in FP32, reduces intra-warp in FP32, then sums the 8 warps in FP64.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dBackwardWeight3x3Stage1Kernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    double *__restrict__ partials, float *__restrict__ direct_out, IndexT c,
    IndexT h_in, IndexT w_in, IndexT stride_h, IndexT stride_w, IndexT pad_h,
    IndexT pad_w, IndexT h_out, IndexT w_out, IndexT m, int spatial_blocks) {
  __shared__ float warp_sums[kReduceStage1NumWarps][9];

  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const int sb = blockIdx.y;

  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT chunk = (m + spatial_blocks - 1) / spatial_blocks;
  const IndexT m_start = static_cast<IndexT>(sb) * chunk;
  const IndexT m_end_raw = m_start + chunk;
  const IndexT m_end = (m_end_raw < m) ? m_end_raw : m;

  float local_sum[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (IndexT idx = m_start + static_cast<IndexT>(threadIdx.x); idx < m_end;
       idx += kReduceStage1BlockSize) {
    const IndexT bi = idx / hw_out;
    const IndexT s = idx % hw_out;
    const IndexT oh = s / w_out;
    const IndexT ow = s % w_out;

    const float dy = Cast<float>(grad_output[(bi * c + ch) * hw_out + s]);
    const T *x_plane = input + (bi * c + ch) * hw_in;
    const IndexT ih_base = oh * stride_h - pad_h;
    const IndexT iw_base = ow * stride_w - pad_w;

#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const IndexT ih = ih_base + kh;
      if (ih >= 0 && ih < h_in) {
        const T *x_row = x_plane + ih * w_in;
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const IndexT iw = iw_base + kw;
          if (iw >= 0 && iw < w_in) {
            local_sum[kh * 3 + kw] += dy * Cast<float>(x_row[iw]);
          }
        }
      }
    }
  }

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    const float wsum = WarpReduceSumFloat(local_sum[k]);
    if (lane_id == 0) {
      warp_sums[warp_id][k] = wsum;
    }
  }
  __syncthreads();

  if (threadIdx.x < 9) {
    const int k = static_cast<int>(threadIdx.x);
    double block_sum = 0.0;
#pragma unroll
    for (int w = 0; w < kReduceStage1NumWarps; ++w) {
      block_sum += static_cast<double>(warp_sums[w][k]);
    }
    const int64_t w_idx = static_cast<int64_t>(ch) * 9 + k;
    if (spatial_blocks == 1) {
      direct_out[w_idx] = static_cast<float>(block_sum);
    } else {
      partials[w_idx * spatial_blocks + sb] = block_sum;
    }
  }
}

// Generic 2D-grid Stage 1 depthwise backward-weight reduction:
//   grid = (c * k_h * k_w, spatial_blocks), block = 256.
// Per-thread and intra-warp sums stay in FP32, then merge across warps and
// Stage 2 in FP64 for accuracy and bitwise determinism.
template <typename T, typename IndexT>
__global__ void DepthwiseConv2dBackwardWeightStage1Kernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    double *__restrict__ partials, float *__restrict__ direct_out, IndexT c,
    IndexT h_in, IndexT w_in, IndexT k_h, IndexT k_w, IndexT stride_h,
    IndexT stride_w, IndexT pad_h, IndexT pad_w, IndexT h_out, IndexT w_out,
    IndexT m, int spatial_blocks) {
  __shared__ float warp_smem[kReduceStage1NumWarps];

  const int64_t w_idx = blockIdx.x;
  const int sb = blockIdx.y;
  const IndexT k_hw = k_h * k_w;
  const IndexT ch = static_cast<IndexT>(w_idx / k_hw);
  const IndexT k_rem = static_cast<IndexT>(w_idx % k_hw);
  const IndexT kh = k_rem / k_w;
  const IndexT kw = k_rem % k_w;

  const IndexT hw_in = h_in * w_in;
  const IndexT hw_out = h_out * w_out;
  const IndexT chunk = (m + spatial_blocks - 1) / spatial_blocks;
  const IndexT m_start = static_cast<IndexT>(sb) * chunk;
  const IndexT m_end_raw = m_start + chunk;
  const IndexT m_end = (m_end_raw < m) ? m_end_raw : m;

  float local_sum = 0.0f;
  for (IndexT idx = m_start + static_cast<IndexT>(threadIdx.x); idx < m_end;
       idx += kReduceStage1BlockSize) {
    const IndexT bi = idx / hw_out;
    const IndexT s = idx % hw_out;
    const IndexT oh = s / w_out;
    const IndexT ow = s % w_out;
    const IndexT ih = oh * stride_h - pad_h + kh;
    const IndexT iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy = Cast<float>(grad_output[(bi * c + ch) * hw_out + s]);
      const float x =
          Cast<float>(input[(bi * c + ch) * hw_in + ih * w_in + iw]);
      local_sum += dy * x;
    }
  }

  const double block_sum =
      BlockReduceSumFloatToDouble<kReduceStage1BlockSize>(local_sum, warp_smem);
  if (threadIdx.x == 0) {
    if (spatial_blocks == 1) {
      direct_out[w_idx] = static_cast<float>(block_sum);
    } else {
      partials[w_idx * spatial_blocks + sb] = block_sum;
    }
  }
}

// 2D-grid Stage 1 bias gradient reduction:
//   grid = (c_out, spatial_blocks), block = 256.
// Per-thread and intra-warp sums use FP32; inter-warp and Stage-2 merge use
// FP64.
template <typename T, typename IndexT>
__global__ void Conv2dBackwardBiasStage1Kernel(
    const T *__restrict__ grad_output, double *__restrict__ partials,
    float *__restrict__ direct_out, IndexT c_out, IndexT hw_out, IndexT m,
    int spatial_blocks) {
  __shared__ float warp_smem[kReduceStage1NumWarps];

  const IndexT oc = static_cast<IndexT>(blockIdx.x);
  const int sb = blockIdx.y;
  const IndexT chunk = (m + spatial_blocks - 1) / spatial_blocks;
  const IndexT m_start = static_cast<IndexT>(sb) * chunk;
  const IndexT m_end_raw = m_start + chunk;
  const IndexT m_end = (m_end_raw < m) ? m_end_raw : m;

  float local_sum = 0.0f;
  for (IndexT idx = m_start + static_cast<IndexT>(threadIdx.x); idx < m_end;
       idx += kReduceStage1BlockSize) {
    const IndexT bi = idx / hw_out;
    const IndexT s = idx % hw_out;
    local_sum += Cast<float>(grad_output[(bi * c_out + oc) * hw_out + s]);
  }

  const double block_sum =
      BlockReduceSumFloatToDouble<kReduceStage1BlockSize>(local_sum, warp_smem);
  if (threadIdx.x == 0) {
    if (spatial_blocks == 1) {
      direct_out[oc] = static_cast<float>(block_sum);
    } else {
      partials[static_cast<int64_t>(oc) * spatial_blocks + sb] = block_sum;
    }
  }
}

// Generic Stage 2 FP64 reduction: reduces `spatial_blocks` partials per output
// index into `output[blockIdx.x]`.
template <typename T>
__global__ void ReducePartialsStage2Kernel(const double *__restrict__ partials,
                                           T *__restrict__ output,
                                           int spatial_blocks) {
  using BlockReduce = cub::BlockReduce<double, kReduceStage2BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t out_idx = blockIdx.x;
  const double val = (threadIdx.x < spatial_blocks)
                         ? partials[out_idx * spatial_blocks + threadIdx.x]
                         : 0.0;
  const double total = BlockReduce(temp_storage).Sum(val);
  if (threadIdx.x == 0) {
    output[out_idx] = Cast<T>(total);
  }
}

template <typename T>
void LaunchAddBiasNCHW(T *output, const T *bias, int64_t total_elems,
                       int64_t c_out, int64_t hw_out, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw_out / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    const auto cfg = MakeLaunch1D(total_vecs);
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      AddBiasNCHWKernel<T, IndexT, VecSize><<<cfg.grid, cfg.block, 0, stream>>>(
          output, bias, static_cast<IndexT>(total_vecs),
          static_cast<IndexT>(c_out), static_cast<IndexT>(hw_vec));
    });
  };
  if ((hw_out % kMaxVec == 0) && IsAligned16(output)) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchNCHWToCNHW(const T *src, T *dst, int64_t cur_n, int64_t c,
                      int64_t hw, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const int64_t total = c * cur_n * hw;
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int64_t total_vecs = total / VecSize;
    const auto cfg = MakeLaunch1D(total_vecs);
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      NCHWToCNHWKernel<T, IndexT, VecSize><<<cfg.grid, cfg.block, 0, stream>>>(
          src, dst, static_cast<IndexT>(cur_n), static_cast<IndexT>(c),
          static_cast<IndexT>(hw_vec));
    });
  };
  if ((hw % kMaxVec == 0) && IsAligned16(src) && IsAligned16(dst)) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchCNHWToNCHWWithBias(const T *src, const T *bias, T *dst,
                              int64_t cur_n, int64_t c, int64_t hw,
                              cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const int64_t total = c * cur_n * hw;
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int64_t total_vecs = total / VecSize;
    const auto cfg = MakeLaunch1D(total_vecs);
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      CNHWToNCHWWithBiasKernel<T, IndexT, VecSize>
          <<<cfg.grid, cfg.block, 0, stream>>>(
              src, bias, dst, static_cast<IndexT>(cur_n),
              static_cast<IndexT>(c), static_cast<IndexT>(hw_vec));
    });
  };
  if ((hw % kMaxVec == 0) && IsAligned16(src) && IsAligned16(dst)) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchIm2ColMergedN(const T *input, T *col, int64_t cur_n,
                         const Conv2dShape &shape, int64_t stride_h,
                         int64_t stride_w, int64_t pad_h, int64_t pad_w,
                         cudaStream_t stream) {
  const int64_t work_total = shape.c_in * cur_n * shape.hw_out;
  const int64_t col_total = work_total * shape.k_h * shape.k_w;
  const int64_t in_total = cur_n * shape.c_in * shape.hw_in;
  const int64_t max_elem = std::max(col_total, in_total);

  if constexpr (sizeof(T) == 2) {
    if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 1 && stride_w == 1 &&
        pad_h == 1 && pad_w == 1 && shape.h_out == shape.h_in &&
        shape.w_out == shape.w_in) {
      auto launch_vec = [&]<int VecSize>() {
        const auto cfg = MakeLaunch1D(work_total / VecSize);
        DispatchIndexType(max_elem, [&]<typename IndexT>() {
          Im2ColMergedN3x3S1P1VecKernel<T, IndexT, VecSize>
              <<<cfg.grid, cfg.block, 0, stream>>>(
                  input, col, static_cast<IndexT>(cur_n),
                  static_cast<IndexT>(shape.c_in),
                  static_cast<IndexT>(shape.h_in),
                  static_cast<IndexT>(shape.w_in));
        });
        CUDA_CHECK(cudaGetLastError());
      };
      if ((shape.w_out % 8 == 0) && IsAligned16(input) && IsAligned16(col)) {
        launch_vec.template operator()<8>();
        return;
      }
      if ((shape.w_out % 4 == 0) && IsAlignedBytes(input, 8) &&
          IsAlignedBytes(col, 8)) {
        launch_vec.template operator()<4>();
        return;
      }
    }
  }

  const auto cfg = MakeLaunch1D(work_total);
  const bool is_3x3 = (shape.k_h == 3 && shape.k_w == 3);
  DispatchIndexType(max_elem, [&]<typename IndexT>() {
    auto launch = [&]<bool kKernel3x3>() {
      Im2ColMergedNKernel<T, IndexT, kKernel3x3>
          <<<cfg.grid, cfg.block, 0, stream>>>(
              input, col, static_cast<IndexT>(cur_n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.k_h),
              static_cast<IndexT>(shape.k_w), static_cast<IndexT>(stride_h),
              static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
              static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    };
    if (is_3x3) {
      launch.template operator()<true>();
    } else {
      launch.template operator()<false>();
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchCol2ImMergedNGather(const T *dcol, T *grad_input, int64_t cur_n,
                               const Conv2dShape &shape, int64_t stride_h,
                               int64_t stride_w, int64_t pad_h, int64_t pad_w,
                               cudaStream_t stream) {
  const int64_t in_total = cur_n * shape.c_in * shape.hw_in;
  const int64_t dcol_total =
      shape.c_in * shape.k_h * shape.k_w * cur_n * shape.hw_out;
  const int64_t max_elem = std::max(in_total, dcol_total);

  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 1 && stride_w == 1 &&
      pad_h == 1 && pad_w == 1 && shape.h_out == shape.h_in &&
      shape.w_out == shape.w_in) {
    constexpr int kMaxVec = kVecSize<T>;
    auto launch_vec = [&]<int VecSize>() {
      const auto cfg = MakeLaunch1D(in_total / VecSize);
      DispatchIndexType(max_elem, [&]<typename IndexT>() {
        Col2ImMergedNGather3x3S1P1VecKernel<T, IndexT, VecSize>
            <<<cfg.grid, cfg.block, 0, stream>>>(
                dcol, grad_input, static_cast<IndexT>(cur_n),
                static_cast<IndexT>(shape.c_in),
                static_cast<IndexT>(shape.h_in),
                static_cast<IndexT>(shape.w_in));
      });
      CUDA_CHECK(cudaGetLastError());
    };
    if ((shape.w_in % kMaxVec == 0) && IsAligned16(dcol) &&
        IsAligned16(grad_input)) {
      launch_vec.template operator()<kMaxVec>();
      return;
    }
    if constexpr (sizeof(T) == 2) {
      if ((shape.w_in % 4 == 0) && IsAlignedBytes(dcol, 8) &&
          IsAlignedBytes(grad_input, 8)) {
        launch_vec.template operator()<4>();
        return;
      }
    }
  }

  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 2 && stride_w == 2 &&
      pad_h == 1 && pad_w == 1 && shape.h_in == 2 * shape.h_out &&
      shape.w_in == 2 * shape.w_out &&
      IsAlignedBytes(grad_input, 2 * sizeof(T))) {
    const auto quad_cfg = MakeLaunch1D(cur_n * shape.c_in * shape.hw_out);
    DispatchIndexType(max_elem, [&]<typename IndexT>() {
      Col2ImMergedNGather3x3S2P1QuadKernel<T, IndexT>
          <<<quad_cfg.grid, quad_cfg.block, 0, stream>>>(
              dcol, grad_input, static_cast<IndexT>(cur_n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const auto cfg = MakeLaunch1D(in_total);
  const bool is_stride1 = (stride_h == 1 && stride_w == 1);
  DispatchIndexType(max_elem, [&]<typename IndexT>() {
    auto launch = [&]<bool kStride1>() {
      Col2ImMergedNGatherKernel<T, IndexT, kStride1>
          <<<cfg.grid, cfg.block, 0, stream>>>(
              dcol, grad_input, static_cast<IndexT>(cur_n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.k_h),
              static_cast<IndexT>(shape.k_w), static_cast<IndexT>(stride_h),
              static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
              static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    };
    if (is_stride1) {
      launch.template operator()<true>();
    } else {
      launch.template operator()<false>();
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchDepthwiseForward(const T *x_ptr, const T *w_ptr, const T *b_ptr,
                            T *y_ptr, const Conv2dShape &shape,
                            int64_t stride_h, int64_t stride_w, int64_t pad_h,
                            int64_t pad_w, cudaStream_t stream) {
  const int64_t nc_total = shape.n * shape.c_in;
  const int64_t total_out = nc_total * shape.hw_out;
  const int64_t total_in = nc_total * shape.hw_in;

  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 1 && stride_w == 1 &&
      shape.c_in <= std::numeric_limits<int>::max() &&
      shape.hw_in <= std::numeric_limits<int>::max() &&
      shape.hw_out <= std::numeric_limits<int>::max()) {
    auto launch_tiled = [&]<int kTileH, int kTileW, int kPlanesPerBlock>() {
      const int64_t tiles_w = CEIL_DIV(shape.w_out, kTileW);
      const int64_t tiles_h = CEIL_DIV(shape.h_out, kTileH);
      const int64_t nc_groups = CEIL_DIV(nc_total, kPlanesPerBlock);
      if (nc_groups <= std::numeric_limits<int>::max() && tiles_w <= 65535 &&
          tiles_h <= 65535) {
        const dim3 grid(static_cast<unsigned int>(nc_groups),
                        static_cast<unsigned int>(tiles_w),
                        static_cast<unsigned int>(tiles_h));
        const dim3 block(kTileW, kTileH, kPlanesPerBlock);
        DepthwiseConv2dForward3x3Stride1TiledKernel<T, kTileH, kTileW,
                                                    kPlanesPerBlock>
            <<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, y_ptr, nc_total,
                static_cast<int>(shape.c_in), static_cast<int>(shape.h_in),
                static_cast<int>(shape.w_in), static_cast<int>(pad_h),
                static_cast<int>(pad_w), static_cast<int>(shape.h_out),
                static_cast<int>(shape.w_out));
        CUDA_CHECK(cudaGetLastError());
        return true;
      }
      return false;
    };
    bool launched = false;
    if (shape.h_out <= 4 && shape.w_out <= 4) {
      launched = launch_tiled.template operator()<4, 4, 4>();
    } else if (shape.h_out <= 8 && shape.w_out <= 8) {
      launched = launch_tiled.template operator()<8, 8, 1>();
    } else {
      launched = launch_tiled.template operator()<16, 16, 1>();
    }
    if (launched) {
      return;
    }
  }

  const auto cfg = MakeLaunch1D(total_out);
  const int64_t max_elem = std::max(total_out, total_in);
  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 2 && stride_w == 2) {
    DispatchIndexType(max_elem, [&]<typename IndexT>() {
      DepthwiseConv2dForward3x3Stride2Kernel<T, IndexT>
          <<<cfg.grid, cfg.block, 0, stream>>>(
              x_ptr, w_ptr, b_ptr, y_ptr, static_cast<IndexT>(shape.n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(pad_h),
              static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  DispatchIndexType(max_elem, [&]<typename IndexT>() {
    DepthwiseConv2dForwardKernel<T, IndexT><<<cfg.grid, cfg.block, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, y_ptr, static_cast<IndexT>(shape.n),
        static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
        static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.k_h),
        static_cast<IndexT>(shape.k_w), static_cast<IndexT>(stride_h),
        static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
        static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
        static_cast<IndexT>(shape.w_out));
  });
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchDepthwiseBackwardInput(const T *dy_ptr, const T *w_ptr, T *dx_ptr,
                                  const Conv2dShape &shape, int64_t stride_h,
                                  int64_t stride_w, int64_t pad_h,
                                  int64_t pad_w, cudaStream_t stream) {
  const int64_t nc_total = shape.n * shape.c_in;
  const int64_t total_in = nc_total * shape.hw_in;
  const int64_t total_out = nc_total * shape.hw_out;

  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 1 && stride_w == 1 &&
      shape.c_in <= std::numeric_limits<int>::max() &&
      shape.hw_in <= std::numeric_limits<int>::max() &&
      shape.hw_out <= std::numeric_limits<int>::max()) {
    auto launch_tiled = [&]<int kTileH, int kTileW, int kPlanesPerBlock>() {
      const int64_t tiles_w = CEIL_DIV(shape.w_in, kTileW);
      const int64_t tiles_h = CEIL_DIV(shape.h_in, kTileH);
      const int64_t nc_groups = CEIL_DIV(nc_total, kPlanesPerBlock);
      if (nc_groups <= std::numeric_limits<int>::max() && tiles_w <= 65535 &&
          tiles_h <= 65535) {
        const dim3 grid(static_cast<unsigned int>(nc_groups),
                        static_cast<unsigned int>(tiles_w),
                        static_cast<unsigned int>(tiles_h));
        const dim3 block(kTileW, kTileH, kPlanesPerBlock);
        DepthwiseConv2dBackwardInput3x3Stride1TiledKernel<T, kTileH, kTileW,
                                                          kPlanesPerBlock>
            <<<grid, block, 0, stream>>>(
                dy_ptr, w_ptr, dx_ptr, nc_total, static_cast<int>(shape.c_in),
                static_cast<int>(shape.h_in), static_cast<int>(shape.w_in),
                static_cast<int>(pad_h), static_cast<int>(pad_w),
                static_cast<int>(shape.h_out), static_cast<int>(shape.w_out));
        CUDA_CHECK(cudaGetLastError());
        return true;
      }
      return false;
    };
    bool launched = false;
    if (shape.h_in <= 4 && shape.w_in <= 4) {
      launched = launch_tiled.template operator()<4, 4, 4>();
    } else if (shape.h_in <= 8 && shape.w_in <= 8) {
      launched = launch_tiled.template operator()<8, 8, 1>();
    } else {
      launched = launch_tiled.template operator()<16, 16, 1>();
    }
    if (launched) {
      return;
    }
  }

  const int64_t max_elem = std::max(total_in, total_out);
  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 2 && stride_w == 2 &&
      pad_h == 1 && pad_w == 1 && shape.h_in == 2 * shape.h_out &&
      shape.w_in == 2 * shape.w_out && IsAlignedBytes(dx_ptr, 2 * sizeof(T))) {
    const auto quad_cfg = MakeLaunch1D(total_out);
    DispatchIndexType(max_elem, [&]<typename IndexT>() {
      DepthwiseConv2dBackwardInput3x3Stride2QuadKernel<T, IndexT>
          <<<quad_cfg.grid, quad_cfg.block, 0, stream>>>(
              dy_ptr, w_ptr, dx_ptr, static_cast<IndexT>(shape.n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const auto cfg = MakeLaunch1D(total_in);
  if (shape.k_h == 3 && shape.k_w == 3 && stride_h == 2 && stride_w == 2) {
    DispatchIndexType(max_elem, [&]<typename IndexT>() {
      DepthwiseConv2dBackwardInput3x3Stride2Kernel<T, IndexT>
          <<<cfg.grid, cfg.block, 0, stream>>>(
              dy_ptr, w_ptr, dx_ptr, static_cast<IndexT>(shape.n),
              static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
              static_cast<IndexT>(shape.w_in), static_cast<IndexT>(pad_h),
              static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
              static_cast<IndexT>(shape.w_out));
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  DispatchIndexType(max_elem, [&]<typename IndexT>() {
    DepthwiseConv2dBackwardInputKernel<T, IndexT>
        <<<cfg.grid, cfg.block, 0, stream>>>(
            dy_ptr, w_ptr, dx_ptr, static_cast<IndexT>(shape.n),
            static_cast<IndexT>(shape.c_in), static_cast<IndexT>(shape.h_in),
            static_cast<IndexT>(shape.w_in), static_cast<IndexT>(shape.k_h),
            static_cast<IndexT>(shape.k_w), static_cast<IndexT>(stride_h),
            static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
            static_cast<IndexT>(pad_w), static_cast<IndexT>(shape.h_out),
            static_cast<IndexT>(shape.w_out));
  });
  CUDA_CHECK(cudaGetLastError());
}

struct ReductionPartials {
  int spatial_blocks = 1;
  std::optional<Tensor> buf;
  double *ptr = nullptr;
};

ReductionPartials AllocateReductionPartials(int64_t num_outputs, int64_t m,
                                            const Device &device) {
  ReductionPartials out;
  out.spatial_blocks = ComputeSpatialBlocks(m);
  if (out.spatial_blocks > 1) {
    out.buf.emplace(std::vector<int64_t>{num_outputs * out.spatial_blocks},
                    DataType::kFLOAT64, device);
    out.ptr = static_cast<double *>(out.buf->DataPtr());
  }
  return out;
}

template <typename T>
void MaybeLaunchStage2Reduction(const ReductionPartials &partials, T *output,
                                int64_t num_outputs, cudaStream_t stream) {
  if (partials.spatial_blocks > 1) {
    ReducePartialsStage2Kernel<T>
        <<<static_cast<unsigned int>(num_outputs), kReduceStage2BlockSize, 0,
           stream>>>(partials.ptr, output, partials.spatial_blocks);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <typename T>
using GradWeightT =
    std::conditional_t<std::is_same_v<T, double>, double, float>;

// Per-call convolution parameters shared by the chunked general-path helpers.
struct Conv2dChunkContext {
  Device device;
  Conv2dShape shape;
  int64_t stride_h;
  int64_t stride_w;
  int64_t pad_h;
  int64_t pad_w;
  int64_t groups;
  DataType dtype;
  cudaStream_t stream;
};

Conv2dChunkContext MakeChunkContext(const Device &device,
                                    const Conv2dShape &shape, int64_t stride_h,
                                    int64_t stride_w, int64_t pad_h,
                                    int64_t pad_w, int64_t groups,
                                    DataType dtype) {
  return Conv2dChunkContext{
      .device = device,
      .shape = shape,
      .stride_h = stride_h,
      .stride_w = stride_w,
      .pad_h = pad_h,
      .pad_w = pad_w,
      .groups = groups,
      .dtype = dtype,
      .stream = GetCudaStream(device),
  };
}

// Returns GEMM-ready input columns [groups, k_size, cur_n * hw_out] of one
// chunk: im2col for general kernels, CNHW for unit 1x1, or the NCHW chunk
// itself for unit 1x1 with cur_n == 1 (identical layout).
template <typename T>
const T *PrepareInputColumns(const Conv2dChunkContext &ctx, const T *x_chunk,
                             T *col_ptr, int64_t cur_n) {
  const Conv2dShape &shape = ctx.shape;
  if (!shape.is_unit_1x1) {
    LaunchIm2ColMergedN(x_chunk, col_ptr, cur_n, shape, ctx.stride_h,
                        ctx.stride_w, ctx.pad_h, ctx.pad_w, ctx.stream);
    return col_ptr;
  }
  if (cur_n == 1) {
    return x_chunk;
  }
  LaunchNCHWToCNHW(x_chunk, col_ptr, cur_n, shape.c_in, shape.hw_in,
                   ctx.stream);
  return col_ptr;
}

// Returns grad_output of one chunk as CNHW [c_out, cur_n * hw_out] (the NCHW
// chunk itself when cur_n == 1).
template <typename T>
const T *PrepareGradOutputCNHW(const Conv2dChunkContext &ctx, const T *dy_chunk,
                               T *dy_cnhw_ptr, int64_t cur_n) {
  if (cur_n == 1) {
    return dy_chunk;
  }
  LaunchNCHWToCNHW(dy_chunk, dy_cnhw_ptr, cur_n, ctx.shape.c_out,
                   ctx.shape.hw_out, ctx.stream);
  return dy_cnhw_ptr;
}

// grad_input of one chunk: dcol = W^T * dY, then deterministic gather col2im
// (or CNHW->NCHW for unit 1x1) into dx_chunk. Unit 1x1 with cur_n == 1 writes
// the GEMM result straight to dx_chunk and never touches dcol_ptr.
template <typename T>
void GradInputGemmChunk(const Conv2dChunkContext &ctx, const T *w_ptr,
                        const T *dy_gemm, T *dcol_ptr, T *dx_chunk,
                        int64_t cur_n) {
  const Conv2dShape &shape = ctx.shape;
  const int64_t p_cols = cur_n * shape.hw_out;
  const bool direct_1x1_n1 = (shape.is_unit_1x1 && cur_n == 1);
  RowMajorGemm(ctx.device, /*trans_a=*/true, /*trans_b=*/false, shape.k_size,
               p_cols, shape.c_out_g, w_ptr, dy_gemm,
               direct_1x1_n1 ? dx_chunk : dcol_ptr, 1.0f, 0.0f, ctx.dtype,
               /*batch_count=*/ctx.groups,
               /*stride_a=*/shape.c_out_g * shape.k_size,
               /*stride_b=*/shape.c_out_g * p_cols,
               /*stride_c=*/shape.k_size * p_cols);
  if (direct_1x1_n1) {
    return;
  }
  if (shape.is_unit_1x1) {
    LaunchCNHWToNCHWWithBias<T>(dcol_ptr, /*bias=*/nullptr, dx_chunk, cur_n,
                                shape.c_in, shape.hw_in, ctx.stream);
  } else {
    LaunchCol2ImMergedNGather(dcol_ptr, dx_chunk, cur_n, shape, ctx.stride_h,
                              ctx.stride_w, ctx.pad_h, ctx.pad_w, ctx.stream);
  }
}

// grad_weight GEMM destination. When k_size is not 8-aligned (e.g. stem
// c_in=3, 3x3 -> k_size=27) while c_out_g is, dW^T [groups, k_size, c_out_g]
// is accumulated instead so cuBLAS sees m = ldc = c_out_g (16B-aligned for
// Split-K and Tensor Cores); FinishGradWeight transposes it back.
template <typename OutT>
struct GradWeightTarget {
  OutT *dw_ptr = nullptr;
  DataType out_dtype = DataType::kFLOAT32;
  std::optional<Tensor> trans_buf;
  OutT *trans_ptr = nullptr;
};

template <typename OutT>
GradWeightTarget<OutT> MakeGradWeightTarget(const Conv2dChunkContext &ctx,
                                            OutT *dw_ptr, DataType out_dtype) {
  const Conv2dShape &shape = ctx.shape;
  GradWeightTarget<OutT> target{.dw_ptr = dw_ptr, .out_dtype = out_dtype};
  if ((shape.k_size % 8 != 0) && (shape.c_out_g % 8 == 0) &&
      (ctx.groups <= 65535) && (CEIL_DIV(shape.k_size, 16) <= 65535) &&
      (CEIL_DIV(shape.c_out_g, 16) <= 65535)) {
    target.trans_buf.emplace(
        std::vector<int64_t>{ctx.groups * shape.k_size * shape.c_out_g},
        out_dtype, ctx.device);
    target.trans_ptr = static_cast<OutT *>(target.trans_buf->DataPtr());
  }
  return target;
}

// Accumulates one chunk's dW += dY * cols^T (beta = 0 for the first chunk).
template <typename T, typename OutT>
void GradWeightGemmChunk(const Conv2dChunkContext &ctx,
                         const GradWeightTarget<OutT> &target,
                         const T *col_gemm, const T *dy_gemm, int64_t cur_n,
                         float beta) {
  const Conv2dShape &shape = ctx.shape;
  const int64_t p_cols = cur_n * shape.hw_out;
  if (target.trans_ptr != nullptr) {
    RowMajorGemm(ctx.device, /*trans_a=*/false, /*trans_b=*/true, shape.k_size,
                 shape.c_out_g, p_cols, col_gemm, dy_gemm, target.trans_ptr,
                 1.0f, beta, ctx.dtype, target.out_dtype,
                 /*batch_count=*/ctx.groups,
                 /*stride_a=*/shape.k_size * p_cols,
                 /*stride_b=*/shape.c_out_g * p_cols,
                 /*stride_c=*/shape.k_size * shape.c_out_g);
  } else {
    RowMajorGemm(ctx.device, /*trans_a=*/false, /*trans_b=*/true, shape.c_out_g,
                 shape.k_size, p_cols, dy_gemm, col_gemm, target.dw_ptr, 1.0f,
                 beta, ctx.dtype, target.out_dtype,
                 /*batch_count=*/ctx.groups,
                 /*stride_a=*/shape.c_out_g * p_cols,
                 /*stride_b=*/shape.k_size * p_cols,
                 /*stride_c=*/shape.c_out_g * shape.k_size);
  }
}

template <typename OutT>
void FinishGradWeight(const Conv2dChunkContext &ctx,
                      const GradWeightTarget<OutT> &target) {
  if (target.trans_ptr == nullptr) {
    return;
  }
  const Conv2dShape &shape = ctx.shape;
  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(shape.c_out_g, 16)),
                  static_cast<unsigned int>(CEIL_DIV(shape.k_size, 16)),
                  static_cast<unsigned int>(ctx.groups));
  const dim3 block(16, 16);
  BatchedTranspose2DKernel<OutT><<<grid, block, 0, ctx.stream>>>(
      target.trans_ptr, target.dw_ptr, shape.k_size, shape.c_out_g);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_EQ(weight->Dims().size(), 4u);

  const int64_t h_out =
      (input->Dims()[2] + 2 * pad_h - weight->Dims()[2]) / stride_h + 1;
  const int64_t w_out =
      (input->Dims()[3] + 2 * pad_w - weight->Dims()[3]) / stride_w + 1;
  const Conv2dShape shape =
      MakeConv2dShape(input->Dims(), weight->Dims(), h_out, w_out, stride_h,
                      stride_w, pad_h, pad_w, groups);

  const Device device = input->GetDevice();
  const DataType dtype = input->Dtype();
  const cudaStream_t stream = GetCudaStream(device);
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c_out, shape.h_out, shape.w_out},
      dtype, device);

  if (CanUseWinograd3x3(shape, dtype, stride_h, stride_w, pad_h, pad_w, groups,
                        /*forward=*/true)) {
    Winograd3x3Forward(
        device, ToWinogradShape(shape),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
        static_cast<float *>(output->DataPtr()));
    return output;
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [&]<typename T>() {
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        const auto *b_ptr =
            bias ? static_cast<const T *>(bias->DataPtr()) : nullptr;
        auto *y_ptr = static_cast<T *>(output->DataPtr());

        if (CanUseZeroCopyPointwise<T>(shape)) {
          // Zero-copy strided-batched GEMM with weight stride=0 when HW is
          // large enough to saturate cuBLAS M-tiling (or >= 64 and 8-aligned in
          // BF16/FP16 for Tensor Cores); smaller HW with N > 1 uses the
          // merged-N CNHW + single GEMM path below.
          RowMajorGemm(device, /*trans_a=*/false, /*trans_b=*/false,
                       shape.c_out, shape.hw_out, shape.c_in, w_ptr, x_ptr,
                       y_ptr, 1.0f, 0.0f, dtype, /*batch_count=*/shape.n,
                       /*stride_a=*/0, /*stride_b=*/shape.c_in * shape.hw_in,
                       /*stride_c=*/shape.c_out * shape.hw_out);
          if (b_ptr != nullptr) {
            LaunchAddBiasNCHW(y_ptr, b_ptr,
                              shape.n * shape.c_out * shape.hw_out, shape.c_out,
                              shape.hw_out, stream);
          }
          return;
        }

        if (shape.is_depthwise) {
          LaunchDepthwiseForward(x_ptr, w_ptr, b_ptr, y_ptr, shape, stride_h,
                                 stride_w, pad_h, pad_w, stream);
          return;
        }

        // General path: merged-N chunked im2col (or NCHW->CNHW for unit 1x1)
        // + cuBLAS GEMM + CNHW->NCHW.
        const auto ctx = MakeChunkContext(device, shape, stride_h, stride_w,
                                          pad_h, pad_w, groups, dtype);
        auto ws = AllocateChunkedWorkspace(shape, device, sizeof(T));
        auto *col_ptr = static_cast<T *>(ws.col_ptr);
        auto *y_cnhw_ptr = static_cast<T *>(ws.cnhw_ptr);

        for (int64_t n_start = 0; n_start < shape.n; n_start += ws.n_chunk) {
          const int64_t cur_n = std::min(ws.n_chunk, shape.n - n_start);
          const int64_t p_cols = cur_n * shape.hw_out;
          const T *x_chunk = x_ptr + n_start * shape.c_in * shape.hw_in;
          T *y_chunk = y_ptr + n_start * shape.c_out * shape.hw_out;

          const T *col_gemm = PrepareInputColumns(ctx, x_chunk, col_ptr, cur_n);

          const bool use_cnhw = (cur_n > 1);
          T *gemm_dst = use_cnhw ? y_cnhw_ptr : y_chunk;
          RowMajorGemm(ctx.device, /*trans_a=*/false, /*trans_b=*/false,
                       shape.c_out_g, p_cols, shape.k_size, w_ptr, col_gemm,
                       gemm_dst, 1.0f, 0.0f, ctx.dtype,
                       /*batch_count=*/ctx.groups,
                       /*stride_a=*/shape.c_out_g * shape.k_size,
                       /*stride_b=*/shape.k_size * p_cols,
                       /*stride_c=*/shape.c_out_g * p_cols);

          const int64_t y_total = shape.c_out * p_cols;
          if (use_cnhw) {
            LaunchCNHWToNCHWWithBias(y_cnhw_ptr, b_ptr, y_chunk, cur_n,
                                     shape.c_out, shape.hw_out, ctx.stream);
          } else if (b_ptr != nullptr) {
            LaunchAddBiasNCHW(y_chunk, b_ptr, y_total, shape.c_out,
                              shape.hw_out, ctx.stream);
          }
        }
      },
      "CUDA Conv2dForward");

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(weight->Dims().size(), 4u);
  CHECK_EQ(input_dims.size(), 4u);

  const Conv2dShape shape = MakeConv2dShape(
      input_dims, weight->Dims(), grad_output->Dims()[2],
      grad_output->Dims()[3], stride_h, stride_w, pad_h, pad_w, groups);

  const Device device = grad_output->GetDevice();
  const DataType dtype = weight->Dtype();
  const cudaStream_t stream = GetCudaStream(device);
  auto dy_aligned = AlignDtype(grad_output, dtype);
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);

  if (CanUseWinograd3x3(shape, dtype, stride_h, stride_w, pad_h, pad_w, groups,
                        /*forward=*/false)) {
    Winograd3x3BackwardInput(device, ToWinogradShape(shape),
                             static_cast<const float *>(dy_aligned->DataPtr()),
                             static_cast<const float *>(weight->DataPtr()),
                             static_cast<float *>(grad_input->DataPtr()));
    return grad_input;
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [&]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(dy_aligned->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        auto *dx_ptr = static_cast<T *>(grad_input->DataPtr());

        if (CanUseZeroCopyPointwise<T>(shape)) {
          // Zero-copy strided-batched GEMM with weight stride=0 when HW is
          // large enough to saturate cuBLAS M-tiling (or >= 64 and 8-aligned in
          // BF16/FP16 for Tensor Cores); smaller HW with N > 1 uses the
          // merged-N CNHW + single GEMM path below.
          RowMajorGemm(device, /*trans_a=*/true, /*trans_b=*/false, shape.c_in,
                       shape.hw_out, shape.c_out, w_ptr, dy_ptr, dx_ptr, 1.0f,
                       0.0f, dtype, /*batch_count=*/shape.n, /*stride_a=*/0,
                       /*stride_b=*/shape.c_out * shape.hw_out,
                       /*stride_c=*/shape.c_in * shape.hw_in);
          return;
        }

        if (shape.is_depthwise) {
          LaunchDepthwiseBackwardInput(dy_ptr, w_ptr, dx_ptr, shape, stride_h,
                                       stride_w, pad_h, pad_w, stream);
          return;
        }

        // General path: NCHW->CNHW + GEMM + gather-style deterministic col2im
        // (or CNHW->NCHW for unit 1x1).
        const auto ctx = MakeChunkContext(device, shape, stride_h, stride_w,
                                          pad_h, pad_w, groups, dtype);
        auto ws = AllocateChunkedWorkspace(shape, device, sizeof(T));
        auto *col_ptr = static_cast<T *>(ws.col_ptr);
        auto *cnhw_ptr = static_cast<T *>(ws.cnhw_ptr);
        for (int64_t n_start = 0; n_start < shape.n; n_start += ws.n_chunk) {
          const int64_t cur_n = std::min(ws.n_chunk, shape.n - n_start);
          const T *dy_gemm = PrepareGradOutputCNHW(
              ctx, dy_ptr + n_start * shape.c_out * shape.hw_out, cnhw_ptr,
              cur_n);
          GradInputGemmChunk(ctx, w_ptr, dy_gemm, col_ptr,
                             dx_ptr + n_start * shape.c_in * shape.hw_in,
                             cur_n);
        }
      },
      "CUDA Conv2dBackwardInput");

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_EQ(weight_dims.size(), 4u);

  const Conv2dShape shape = MakeConv2dShape(
      input->Dims(), weight_dims, grad_output->Dims()[2],
      grad_output->Dims()[3], stride_h, stride_w, pad_h, pad_w, groups);

  const Device device = grad_output->GetDevice();
  const DataType dtype = input->Dtype();
  const DataType out_dtype = GradParamDtype(dtype);
  const cudaStream_t stream = GetCudaStream(device);
  auto dy_aligned = AlignDtype(grad_output, dtype);
  auto grad_weight = std::make_shared<Tensor>(weight_dims, out_dtype, device);

  if (CanUseWinograd3x3(shape, dtype, stride_h, stride_w, pad_h, pad_w, groups,
                        /*forward=*/false)) {
    Winograd3x3BackwardWeight(device, ToWinogradShape(shape),
                              static_cast<const float *>(dy_aligned->DataPtr()),
                              static_cast<const float *>(input->DataPtr()),
                              static_cast<float *>(grad_weight->DataPtr()));
    return grad_weight;
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [&]<typename T>() {
        using OutT = GradWeightT<T>;
        const auto *dy_ptr = static_cast<const T *>(dy_aligned->DataPtr());
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        auto *dw_ptr = static_cast<OutT *>(grad_weight->DataPtr());

        if (shape.is_depthwise) {
          const int64_t num_weights = shape.c_out * shape.k_h * shape.k_w;
          const int64_t m = shape.n * shape.hw_out;
          const int64_t total_in = shape.n * shape.c_in * shape.hw_in;
          const int64_t total_out = shape.n * shape.c_out * shape.hw_out;
          const int64_t max_elem = std::max(total_in, total_out);
          const auto partials =
              AllocateReductionPartials(num_weights, m, device);

          if (shape.k_h == 3 && shape.k_w == 3) {
            const dim3 grid1(
                static_cast<unsigned int>(shape.c_in),
                static_cast<unsigned int>(partials.spatial_blocks));
            DispatchIndexType(max_elem, [&]<typename IndexT>() {
              DepthwiseConv2dBackwardWeight3x3Stage1Kernel<T, IndexT>
                  <<<grid1, kReduceStage1BlockSize, 0, stream>>>(
                      dy_ptr, x_ptr, partials.ptr, dw_ptr,
                      static_cast<IndexT>(shape.c_in),
                      static_cast<IndexT>(shape.h_in),
                      static_cast<IndexT>(shape.w_in),
                      static_cast<IndexT>(stride_h),
                      static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
                      static_cast<IndexT>(pad_w),
                      static_cast<IndexT>(shape.h_out),
                      static_cast<IndexT>(shape.w_out), static_cast<IndexT>(m),
                      partials.spatial_blocks);
            });
          } else {
            const dim3 grid1(
                static_cast<unsigned int>(num_weights),
                static_cast<unsigned int>(partials.spatial_blocks));
            DispatchIndexType(max_elem, [&]<typename IndexT>() {
              DepthwiseConv2dBackwardWeightStage1Kernel<T, IndexT>
                  <<<grid1, kReduceStage1BlockSize, 0, stream>>>(
                      dy_ptr, x_ptr, partials.ptr, dw_ptr,
                      static_cast<IndexT>(shape.c_in),
                      static_cast<IndexT>(shape.h_in),
                      static_cast<IndexT>(shape.w_in),
                      static_cast<IndexT>(shape.k_h),
                      static_cast<IndexT>(shape.k_w),
                      static_cast<IndexT>(stride_h),
                      static_cast<IndexT>(stride_w), static_cast<IndexT>(pad_h),
                      static_cast<IndexT>(pad_w),
                      static_cast<IndexT>(shape.h_out),
                      static_cast<IndexT>(shape.w_out), static_cast<IndexT>(m),
                      partials.spatial_blocks);
            });
          }
          CUDA_CHECK(cudaGetLastError());

          MaybeLaunchStage2Reduction(partials, dw_ptr, num_weights, stream);
          return;
        }

        // General path: merged-N chunked im2col (or NCHW->CNHW for unit 1x1)
        // + NCHW->CNHW + single large GEMM per group writing FP32 directly.
        const auto ctx = MakeChunkContext(device, shape, stride_h, stride_w,
                                          pad_h, pad_w, groups, dtype);
        auto ws = AllocateChunkedWorkspace(shape, device, sizeof(T));
        auto *col_ptr = static_cast<T *>(ws.col_ptr);
        auto *cnhw_ptr = static_cast<T *>(ws.cnhw_ptr);
        const auto target = MakeGradWeightTarget(ctx, dw_ptr, out_dtype);
        for (int64_t n_start = 0; n_start < shape.n; n_start += ws.n_chunk) {
          const int64_t cur_n = std::min(ws.n_chunk, shape.n - n_start);
          const T *col_gemm = PrepareInputColumns(
              ctx, x_ptr + n_start * shape.c_in * shape.hw_in, col_ptr, cur_n);
          const T *dy_gemm = PrepareGradOutputCNHW(
              ctx, dy_ptr + n_start * shape.c_out * shape.hw_out, cnhw_ptr,
              cur_n);
          GradWeightGemmChunk(ctx, target, col_gemm, dy_gemm, cur_n,
                              /*beta=*/(n_start == 0) ? 0.0f : 1.0f);
        }
        FinishGradWeight(ctx, target);
      },
      "CUDA Conv2dBackwardWeight");

  return grad_weight;
}

// Computes grad_input and grad_weight together. On the chunked general path
// (n_chunk > 1) each chunk transposes dY to CNHW once for both GEMMs and reuses
// the im2col buffer as dcol once the dW GEMM has consumed it (same stream).
// All other paths (depthwise, zero-copy pointwise, Winograd 3x3, mixed dtypes)
// delegate to the standalone kernels, so results are bitwise identical either
// way.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t groups) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_EQ(weight->Dims().size(), 4u);

  const Conv2dShape shape = MakeConv2dShape(
      input->Dims(), weight->Dims(), grad_output->Dims()[2],
      grad_output->Dims()[3], stride_h, stride_w, pad_h, pad_w, groups);

  const Device device = grad_output->GetDevice();
  const DataType dtype = input->Dtype();
  const DataType out_dtype = GradParamDtype(dtype);
  std::shared_ptr<Tensor> grad_input;
  std::shared_ptr<Tensor> grad_weight;

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [&]<typename T>() {
        if (weight->Dtype() != dtype || shape.is_depthwise ||
            CanUseZeroCopyPointwise<T>(shape) ||
            ChunkBatchSizeFor(shape, sizeof(T)) == 1 ||
            CanUseWinograd3x3(shape, dtype, stride_h, stride_w, pad_h, pad_w,
                              groups, /*forward=*/false)) {
          grad_input =
              Conv2dBackwardInput(grad_output, weight, input->Dims(), stride_h,
                                  stride_w, pad_h, pad_w, groups);
          grad_weight =
              Conv2dBackwardWeight(grad_output, input, weight->Dims(), stride_h,
                                   stride_w, pad_h, pad_w, groups);
          return;
        }

        using OutT = GradWeightT<T>;
        auto dy_aligned = AlignDtype(grad_output, dtype);
        grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);
        grad_weight =
            std::make_shared<Tensor>(weight->Dims(), out_dtype, device);
        const auto *dy_ptr = static_cast<const T *>(dy_aligned->DataPtr());
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        auto *dx_ptr = static_cast<T *>(grad_input->DataPtr());
        auto *dw_ptr = static_cast<OutT *>(grad_weight->DataPtr());

        const auto ctx = MakeChunkContext(device, shape, stride_h, stride_w,
                                          pad_h, pad_w, groups, dtype);
        auto ws = AllocateChunkedWorkspace(shape, device, sizeof(T));
        auto *col_ptr = static_cast<T *>(ws.col_ptr);
        auto *cnhw_ptr = static_cast<T *>(ws.cnhw_ptr);
        const auto target = MakeGradWeightTarget(ctx, dw_ptr, out_dtype);
        for (int64_t n_start = 0; n_start < shape.n; n_start += ws.n_chunk) {
          const int64_t cur_n = std::min(ws.n_chunk, shape.n - n_start);
          const T *dy_gemm = PrepareGradOutputCNHW(
              ctx, dy_ptr + n_start * shape.c_out * shape.hw_out, cnhw_ptr,
              cur_n);
          const T *col_gemm = PrepareInputColumns(
              ctx, x_ptr + n_start * shape.c_in * shape.hw_in, col_ptr, cur_n);
          GradWeightGemmChunk(ctx, target, col_gemm, dy_gemm, cur_n,
                              /*beta=*/(n_start == 0) ? 0.0f : 1.0f);
          // col_ptr becomes dcol; a unit 1x1 tail chunk with cur_n == 1 reads
          // x directly and writes dX straight into grad_input instead.
          GradInputGemmChunk(ctx, w_ptr, dy_gemm, col_ptr,
                             dx_ptr + n_start * shape.c_in * shape.hw_in,
                             cur_n);
        }
        FinishGradWeight(ctx, target);
      },
      "CUDA Conv2dBackward");

  return {grad_input, grad_weight};
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  const int64_t n = grad_output->Dims()[0];
  const int64_t c_out = grad_output->Dims()[1];
  const int64_t hw_out = grad_output->Dims()[2] * grad_output->Dims()[3];
  const int64_t m = n * hw_out;
  const int64_t total_out = n * c_out * hw_out;

  const Device device = grad_output->GetDevice();
  const DataType dtype = grad_output->Dtype();
  const DataType out_dtype = GradParamDtype(dtype);
  const cudaStream_t stream = GetCudaStream(device);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{c_out}, out_dtype, device);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [&]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *db_ptr = static_cast<float *>(grad_bias->DataPtr());

        const auto partials = AllocateReductionPartials(c_out, m, device);

        const dim3 grid1(static_cast<unsigned int>(c_out),
                         static_cast<unsigned int>(partials.spatial_blocks));
        DispatchIndexType(total_out, [&]<typename IndexT>() {
          Conv2dBackwardBiasStage1Kernel<T, IndexT>
              <<<grid1, kReduceStage1BlockSize, 0, stream>>>(
                  dy_ptr, partials.ptr, db_ptr, static_cast<IndexT>(c_out),
                  static_cast<IndexT>(hw_out), static_cast<IndexT>(m),
                  partials.spatial_blocks);
        });
        CUDA_CHECK(cudaGetLastError());

        MaybeLaunchStage2Reduction(partials, db_ptr, c_out, stream);
      },
      "CUDA Conv2dBackwardBias");

  return grad_bias;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV2D_KERNEL
