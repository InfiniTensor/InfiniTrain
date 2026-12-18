#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::Cast;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeBatchNormSpatialBlocks;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::DispatchIndexType;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kMaxSpatialBlocks;
using infini_train::common::cuda::kVecSize;
using infini_train::core::cuda::GetCudaStream;

template <typename T>
using StatT = std::conditional_t<std::is_same_v<T, double>, double, float>;

constexpr int kStage1BlockSize = 256;
static_assert(kStage1BlockSize % 32 == 0);
constexpr int kStage1NumWarps = kStage1BlockSize / 32;
constexpr int kStage2BlockSize = kMaxSpatialBlocks;
constexpr int64_t kMinFusedSingleBlockChannels = 32;

inline int Pow2ShiftOrNeg1(int64_t v) {
  return (v > 0 && (v & (v - 1)) == 0)
             ? __builtin_ctzll(static_cast<unsigned long long>(v))
             : -1;
}

struct WelfordData {
  double count;
  double mean;
  double m2;
};
static_assert(sizeof(WelfordData) == 3 * sizeof(double));
static_assert(alignof(WelfordData) <= alignof(double));

template <typename AccumT>
__device__ __forceinline__ AccumT Median3(AccumT a, AccumT b, AccumT c) {
  const AccumT lo = (a < b) ? a : b;
  const AccumT hi = (a < b) ? b : a;
  if (c < lo) {
    return lo;
  }
  if (c > hi) {
    return hi;
  }
  return c;
}

template <typename AccumT>
__device__ __forceinline__ AccumT WarpReduceSum(AccumT val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

struct DoublePair {
  double a;
  double b;
};
static_assert(sizeof(DoublePair) == 2 * sizeof(double));
static_assert(alignof(DoublePair) <= alignof(double));

struct DoublePairSumOp {
  __host__ __device__ __forceinline__ DoublePair
  operator()(const DoublePair &lhs, const DoublePair &rhs) const {
    return {lhs.a + rhs.a, lhs.b + rhs.b};
  }
};

template <typename StatType>
struct BackwardChannelParams {
  StatType w_invstd;
  StatType mean_dy;
  StatType dot_p;
};
static_assert(sizeof(BackwardChannelParams<float>) == 3 * sizeof(float));
static_assert(sizeof(BackwardChannelParams<double>) == 3 * sizeof(double));

template <typename StatType, typename RunningT>
__device__ __forceinline__ void WriteForwardStats(
    const WelfordData &merged, int64_t ch, int64_t m,
    StatType *__restrict__ save_mean, StatType *__restrict__ save_invstd,
    RunningT *__restrict__ running_mean, RunningT *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float momentum, float eps) {
  const double mean_d = merged.mean;
  const double var_biased = merged.m2 / static_cast<double>(m);
  const double invstd_d = 1.0 / sqrt(var_biased + static_cast<double>(eps));

  save_mean[ch] = static_cast<StatType>(mean_d);
  save_invstd[ch] = static_cast<StatType>(invstd_d);

  if (running_mean != nullptr && running_var != nullptr) {
    const double var_unbiased = merged.m2 / static_cast<double>(m - 1);
    const double mom_d = static_cast<double>(momentum);
    const double prev_mean = Cast<double>(running_mean[ch]);
    const double prev_var = Cast<double>(running_var[ch]);
    running_mean[ch] =
        Cast<RunningT>((1.0 - mom_d) * prev_mean + mom_d * mean_d);
    running_var[ch] =
        Cast<RunningT>((1.0 - mom_d) * prev_var + mom_d * var_unbiased);
    if (ch == 0 && num_batches_tracked != nullptr) {
      num_batches_tracked[0] += 1;
    }
  }
}

template <typename T, typename AccumT, typename IndexT, int VecSize>
__device__ __forceinline__ AccumT
SampleChannelScalar(const T *__restrict__ input, IndexT ch, IndexT c,
                    IndexT hw_vec, int hw_shift, IndexT vid, int lane) {
  const IndexT batch = (hw_shift >= 0) ? (vid >> hw_shift) : (vid / hw_vec);
  const IndexT spatial =
      (hw_shift >= 0) ? (vid & (hw_vec - 1)) : (vid % hw_vec);
  const int64_t vec_idx =
      static_cast<int64_t>((batch * c + ch) * hw_vec + spatial);
  const AccumT v = Cast<AccumT>(input[vec_idx * VecSize + lane]);
  return isfinite(v) ? v : AccumT(0);
}

template <typename T, typename AccumT, typename IndexT, int VecSize>
__device__ __forceinline__ WelfordData ComputeChannelChunkWelford(
    const T *__restrict__ input, IndexT ch, IndexT c, IndexT hw_vec,
    int hw_shift, IndexT v_start, IndexT v_end) {
  if (v_start >= v_end) {
    return WelfordData{0.0, 0.0, 0.0};
  }

  __shared__ AccumT s_shift;
  __shared__ AccumT warp_s1[kStage1NumWarps];
  __shared__ AccumT warp_s2[kStage1NumWarps];

  if (threadIdx.x < 32) {
    // Parallel 9-point jittered median-of-medians across warp-0 lanes 0..8:
    // avoids (0, 0) spatial corner aliasing on power-of-2 H*W, resists up to
    // 3 outliers, issues all 9 scalar loads in parallel (1 DRAM latency), and
    // keeps IndexT division widths so register pressure stays low.
    AccumT probe = AccumT(0);
    if (threadIdx.x < 9) {
      const int i = static_cast<int>(threadIdx.x);
      const IndexT v_span = v_end - v_start;
      IndexT vid;
      int lane;
      if (v_span < 9) {
        const int small_span = static_cast<int>(v_span) * VecSize;
        const int elem_rel = (i * (small_span - 1)) / 8;
        vid = v_start + static_cast<IndexT>(elem_rel / VecSize);
        lane = elem_rel % VecSize;
      } else {
        const IndexT v_bucket = v_span / 9;
        const int jitter = i * 13 + (i * (i + 1)) / 2;
        vid = v_start + static_cast<IndexT>(i) * v_bucket +
              static_cast<IndexT>(jitter) % v_bucket;
        lane = jitter % VecSize;
      }
      probe = SampleChannelScalar<T, AccumT, IndexT, VecSize>(
          input, ch, c, hw_vec, hw_shift, vid, lane);
    }
    const AccumT p1 = __shfl_down_sync(0xffffffffu, probe, 1);
    const AccumT p2 = __shfl_down_sync(0xffffffffu, probe, 2);
    const AccumT tri_med = Median3(probe, p1, p2);
    const AccumT m1 = __shfl_down_sync(0xffffffffu, tri_med, 3);
    const AccumT m2 = __shfl_down_sync(0xffffffffu, tri_med, 6);
    if (threadIdx.x == 0) {
      s_shift = Median3(tri_med, m1, m2);
    }
  }
  __syncthreads();

  const AccumT shift = s_shift;
  using VecT = AlignedVector<T, VecSize>;
  const auto *in_vecs = reinterpret_cast<const VecT *>(input);
  AccumT s1 = AccumT(0);
  AccumT s2 = AccumT(0);

  for (IndexT vid = v_start + static_cast<IndexT>(threadIdx.x); vid < v_end;
       vid += kStage1BlockSize) {
    const IndexT batch = (hw_shift >= 0) ? (vid >> hw_shift) : (vid / hw_vec);
    const IndexT spatial =
        (hw_shift >= 0) ? (vid & (hw_vec - 1)) : (vid % hw_vec);
    const VecT v = in_vecs[(batch * c + ch) * hw_vec + spatial];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const AccumT d = Cast<AccumT>(v.val[i]) - shift;
      s1 += d;
      s2 += d * d;
    }
  }

  s1 = WarpReduceSum(s1);
  s2 = WarpReduceSum(s2);
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  if (lane_id == 0) {
    warp_s1[warp_id] = s1;
    warp_s2[warp_id] = s2;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double total_s1 = 0.0;
    double total_s2 = 0.0;
#pragma unroll
    for (int w = 0; w < kStage1NumWarps; ++w) {
      total_s1 += static_cast<double>(warp_s1[w]);
      total_s2 += static_cast<double>(warp_s2[w]);
    }
    const double cnt_d =
        static_cast<double>(v_end - v_start) * static_cast<double>(VecSize);
    const double inv_cnt = 1.0 / cnt_d;
    const double mean_d = static_cast<double>(shift) + total_s1 * inv_cnt;
    const double m2_raw = total_s2 - (total_s1 * total_s1) * inv_cnt;
    // Clamp only negative rounding noise so NaN propagates rather than clamping
    // to 0.
    return WelfordData{cnt_d, mean_d, m2_raw < 0.0 ? 0.0 : m2_raw};
  }
  return WelfordData{0.0, 0.0, 0.0};
}

// Single-block forward reduction (spatial_blocks == 1 via
// ComputeBatchNormSpatialBlocks): avoids scratch allocation and Stage-2 launch
// overhead.
template <typename T, typename StatType, typename RunningT, typename IndexT,
          int VecSize>
__global__ void BatchNorm2dForwardStatsSingleBlockKernel(
    const T *__restrict__ input, StatType *__restrict__ save_mean,
    StatType *__restrict__ save_invstd, RunningT *__restrict__ running_mean,
    RunningT *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, IndexT c, IndexT hw_vec,
    int hw_shift, IndexT m_vec, int64_t m, float momentum, float eps) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const WelfordData merged =
      ComputeChannelChunkWelford<T, StatType, IndexT, VecSize>(
          input, ch, c, hw_vec, hw_shift, 0, m_vec);
  if (threadIdx.x == 0) {
    WriteForwardStats(merged, static_cast<int64_t>(ch), m, save_mean,
                      save_invstd, running_mean, running_var,
                      num_batches_tracked, momentum, eps);
  }
}

// Single-CTA L1-resident fused forward kernel (training, spatial_blocks == 1,
// c >= 32): computes per-channel stats and immediately normalizes while the
// channel slice remains warm in SM L1, keeping 0-ULP parity with the 2-kernel
// path.
template <typename T, typename WeightT, typename StatType, typename RunningT,
          typename IndexT, int VecSize>
__global__ void BatchNorm2dForwardFusedSingleBlockKernel(
    const T *__restrict__ input, const WeightT *__restrict__ weight,
    const WeightT *__restrict__ bias, StatType *__restrict__ save_mean,
    StatType *__restrict__ save_invstd, RunningT *__restrict__ running_mean,
    RunningT *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ output, IndexT c,
    IndexT hw_vec, int hw_shift, IndexT m_vec, int64_t m, float momentum,
    float eps) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const WelfordData merged =
      ComputeChannelChunkWelford<T, StatType, IndexT, VecSize>(
          input, ch, c, hw_vec, hw_shift, 0, m_vec);

  __shared__ StatType s_mean;
  __shared__ StatType s_invstd;
  if (threadIdx.x == 0) {
    WriteForwardStats(merged, static_cast<int64_t>(ch), m, save_mean,
                      save_invstd, running_mean, running_var,
                      num_batches_tracked, momentum, eps);
    s_mean = save_mean[ch];
    s_invstd = save_invstd[ch];
  }
  __syncthreads();

  const StatType mean_val = s_mean;
  const StatType invstd_val = s_invstd;
  const bool has_affine = (weight != nullptr);
  const StatType gamma = has_affine ? Cast<StatType>(weight[ch]) : StatType(1);
  const StatType beta = has_affine ? Cast<StatType>(bias[ch]) : StatType(0);

  using VecT = AlignedVector<T, VecSize>;
  const auto *in_vecs = reinterpret_cast<const VecT *>(input);
  auto *out_vecs = reinterpret_cast<VecT *>(output);
  for (IndexT vid = static_cast<IndexT>(threadIdx.x); vid < m_vec;
       vid += kStage1BlockSize) {
    const IndexT batch = (hw_shift >= 0) ? (vid >> hw_shift) : (vid / hw_vec);
    const IndexT spatial =
        (hw_shift >= 0) ? (vid & (hw_vec - 1)) : (vid % hw_vec);
    const IndexT off = (batch * c + ch) * hw_vec + spatial;
    const VecT x_vec = in_vecs[off];
    VecT y_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const StatType x_hat =
          (Cast<StatType>(x_vec.val[i]) - mean_val) * invstd_val;
      const StatType y = has_affine ? (x_hat * gamma + beta) : x_hat;
      y_vec.val[i] = Cast<T>(y);
    }
    out_vecs[off] = y_vec;
  }
}

// 2D-grid Stage 1 forward reduction: grid = (C, spatial_blocks).
// Uses a shared 9-point median-of-medians block-shift with StatT<T>
// warp-shuffle sums and a single thread-0 FP64 epilogue to avoid per-thread
// FP64 divisions.
template <typename T, typename AccumT, typename IndexT, int VecSize>
__global__ void BatchNorm2dForwardStatsStage1Kernel(
    const T *__restrict__ input, WelfordData *__restrict__ partial_stats,
    IndexT c, IndexT hw_vec, int hw_shift, IndexT m_vec, int spatial_blocks) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const int sb = blockIdx.y;
  const IndexT chunk_vec = (m_vec + spatial_blocks - 1) / spatial_blocks;
  const IndexT v_start = static_cast<IndexT>(sb) * chunk_vec;
  const IndexT v_end_raw = v_start + chunk_vec;
  const IndexT v_end = v_end_raw < m_vec ? v_end_raw : m_vec;

  const WelfordData block_merged =
      ComputeChannelChunkWelford<T, AccumT, IndexT, VecSize>(
          input, ch, c, hw_vec, hw_shift, v_start, v_end);
  if (threadIdx.x == 0) {
    partial_stats[static_cast<int64_t>(ch) * spatial_blocks + sb] =
        block_merged;
  }
}

// Stage 2 forward reduction: 1 block per channel merges `spatial_blocks`
// Welford partials in FP64 via exact Steiner-Huygens sums (zero per-merge
// DDIVs), writes save_mean/save_invstd, updates running stats with unbiased
// variance, and increments int64 num_batches_tracked on block 0.
template <typename StatType, typename RunningT>
__global__ void BatchNorm2dForwardStatsStage2Kernel(
    const WelfordData *__restrict__ partial_stats,
    StatType *__restrict__ save_mean, StatType *__restrict__ save_invstd,
    RunningT *__restrict__ running_mean, RunningT *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, int64_t m, int spatial_blocks,
    float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<double, kStage2BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ double s_mu0;
  __shared__ double s_mean;

  const int64_t ch = blockIdx.x;
  const WelfordData p = (threadIdx.x < spatial_blocks)
                            ? partial_stats[ch * spatial_blocks + threadIdx.x]
                            : WelfordData{0.0, 0.0, 0.0};

  if (threadIdx.x == 0) {
    s_mu0 = (p.count > 0.0 && isfinite(p.mean)) ? p.mean : 0.0;
  }
  __syncthreads();

  const double w_delta = (p.count > 0.0) ? (p.count * (p.mean - s_mu0)) : 0.0;
  const double total_w_delta = BlockReduce(temp_storage).Sum(w_delta);

  if (threadIdx.x == 0) {
    s_mean = s_mu0 + total_w_delta / static_cast<double>(m);
  }
  __syncthreads();

  const double mean_d = s_mean;
  const double diff = p.mean - mean_d;
  const double m2_contrib =
      (p.count > 0.0) ? (p.m2 + p.count * diff * diff) : 0.0;
  const double total_m2 = BlockReduce(temp_storage).Sum(m2_contrib);

  if (threadIdx.x == 0) {
    WriteForwardStats(WelfordData{static_cast<double>(m), mean_d, total_m2}, ch,
                      m, save_mean, save_invstd, running_mean, running_var,
                      num_batches_tracked, momentum, eps);
  }
}

template <typename StatType, typename VarT>
__device__ __forceinline__ StatType ComputeEvalInvStd(VarT var, float eps) {
  if constexpr (std::is_same_v<StatType, double>) {
    return 1.0 / sqrt(Cast<double>(var) + static_cast<double>(eps));
  } else {
    return 1.0f / sqrtf(Cast<float>(var) + eps);
  }
}

template <typename T, typename WeightT, typename StatType, typename StatInT,
          typename IndexT, int VecSize, bool kEvalFromRunning>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ input, const WeightT *__restrict__ weight,
    const WeightT *__restrict__ bias, const StatInT *__restrict__ mean_in,
    const StatInT *__restrict__ invstd_or_var_in, T *__restrict__ output,
    IndexT total_vecs, IndexT c, IndexT hw_vec, float eps) {
  using VecT = AlignedVector<T, VecSize>;
  const auto *in_vecs = reinterpret_cast<const VecT *>(input);
  auto *out_vecs = reinterpret_cast<VecT *>(output);
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    const IndexT ch = (vid / hw_vec) % c;
    const StatType mean_val = Cast<StatType>(mean_in[ch]);
    const StatType invstd_val =
        kEvalFromRunning
            ? ComputeEvalInvStd<StatType>(invstd_or_var_in[ch], eps)
            : Cast<StatType>(invstd_or_var_in[ch]);
    const bool has_affine = (weight != nullptr);
    const StatType gamma =
        has_affine ? Cast<StatType>(weight[ch]) : StatType(1);
    const StatType beta = has_affine ? Cast<StatType>(bias[ch]) : StatType(0);

    const VecT x_vec = in_vecs[vid];
    VecT y_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const StatType x_hat =
          (Cast<StatType>(x_vec.val[i]) - mean_val) * invstd_val;
      const StatType y = has_affine ? (x_hat * gamma + beta) : x_hat;
      y_vec.val[i] = Cast<T>(y);
    }
    out_vecs[vid] = y_vec;
  }
}

template <typename WeightT, typename StatType, typename InvStdOrVarT,
          bool kEvalFromRunning>
__device__ __forceinline__ void WriteBackwardChannelOutputs(
    const DoublePair &total, int64_t ch, int64_t m,
    const WeightT *__restrict__ weight,
    const InvStdOrVarT *__restrict__ invstd_or_var, float eps,
    BackwardChannelParams<StatType> *__restrict__ channel_params,
    WeightT *__restrict__ grad_weight, WeightT *__restrict__ grad_bias) {
  const StatType invstd =
      kEvalFromRunning ? ComputeEvalInvStd<StatType>(invstd_or_var[ch], eps)
                       : Cast<StatType>(invstd_or_var[ch]);
  if (channel_params != nullptr) {
    const StatType gamma =
        (weight != nullptr) ? Cast<StatType>(weight[ch]) : StatType(1);
    const StatType inv_m = StatType(1) / static_cast<StatType>(m);
    channel_params[ch] = {
        gamma * invstd,
        static_cast<StatType>(total.a) * inv_m,
        static_cast<StatType>(total.b * static_cast<double>(invstd)) * invstd *
            inv_m,
    };
  }
  if (grad_weight != nullptr) {
    grad_weight[ch] = Cast<WeightT>(total.b * static_cast<double>(invstd));
  }
  if (grad_bias != nullptr) {
    grad_bias[ch] = Cast<WeightT>(total.a);
  }
}

template <typename T, typename AccumT, typename MeanT, typename IndexT,
          int VecSize>
__device__ __forceinline__ DoublePair ComputeChannelChunkBackwardSums(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const MeanT *__restrict__ mean_ptr, IndexT ch, IndexT c, IndexT hw_vec,
    int hw_shift, IndexT v_start, IndexT v_end) {
  __shared__ AccumT warp_dy[kStage1NumWarps];
  __shared__ AccumT warp_dy_xmu[kStage1NumWarps];

  using VecT = AlignedVector<T, VecSize>;
  const auto *dy_vecs = reinterpret_cast<const VecT *>(grad_output);
  const auto *x_vecs = reinterpret_cast<const VecT *>(input);
  const bool has_input = (input != nullptr);
  const AccumT mean_val = has_input ? Cast<AccumT>(mean_ptr[ch]) : AccumT(0);
  AccumT sum_dy = AccumT(0);
  AccumT sum_dy_xmu = AccumT(0);

  for (IndexT vid = v_start + static_cast<IndexT>(threadIdx.x); vid < v_end;
       vid += kStage1BlockSize) {
    const IndexT batch = (hw_shift >= 0) ? (vid >> hw_shift) : (vid / hw_vec);
    const IndexT spatial =
        (hw_shift >= 0) ? (vid & (hw_vec - 1)) : (vid % hw_vec);
    const IndexT off = (batch * c + ch) * hw_vec + spatial;
    const VecT dy_v = dy_vecs[off];
    if (has_input) {
      const VecT x_v = x_vecs[off];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const AccumT dy = Cast<AccumT>(dy_v.val[i]);
        const AccumT x = Cast<AccumT>(x_v.val[i]);
        sum_dy += dy;
        sum_dy_xmu += dy * (x - mean_val);
      }
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        sum_dy += Cast<AccumT>(dy_v.val[i]);
      }
    }
  }

  sum_dy = WarpReduceSum(sum_dy);
  sum_dy_xmu = WarpReduceSum(sum_dy_xmu);
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  if (lane_id == 0) {
    warp_dy[warp_id] = sum_dy;
    warp_dy_xmu[warp_id] = sum_dy_xmu;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double total_dy = 0.0;
    double total_dy_xmu = 0.0;
#pragma unroll
    for (int w = 0; w < kStage1NumWarps; ++w) {
      total_dy += static_cast<double>(warp_dy[w]);
      total_dy_xmu += static_cast<double>(warp_dy_xmu[w]);
    }
    return DoublePair{total_dy, total_dy_xmu};
  }
  return DoublePair{0.0, 0.0};
}

// Single-block backward reduction (spatial_blocks == 1 via
// ComputeBatchNormSpatialBlocks).
template <typename T, typename WeightT, typename StatType, typename StatInT,
          typename IndexT, int VecSize, bool kEvalFromRunning>
__global__ void BatchNorm2dBackwardReduceSingleBlockKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const WeightT *__restrict__ weight, const StatInT *__restrict__ mean_in,
    const StatInT *__restrict__ invstd_or_var_in, float eps,
    BackwardChannelParams<StatType> *__restrict__ channel_params,
    WeightT *__restrict__ grad_weight, WeightT *__restrict__ grad_bias,
    IndexT c, IndexT hw_vec, int hw_shift, IndexT m_vec, int64_t m) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const DoublePair total =
      ComputeChannelChunkBackwardSums<T, StatType, StatInT, IndexT, VecSize>(
          grad_output, input, mean_in, ch, c, hw_vec, hw_shift, 0, m_vec);
  if (threadIdx.x == 0) {
    WriteBackwardChannelOutputs<WeightT, StatType, StatInT, kEvalFromRunning>(
        total, static_cast<int64_t>(ch), m, weight, invstd_or_var_in, eps,
        channel_params, grad_weight, grad_bias);
  }
}

// Single-CTA L1-resident fused backward kernel (training, need_grad_input,
// spatial_blocks == 1, c >= 32): reduces dWeight/dBias and immediately writes
// grad_input while x and dy stay warm in SM L1, skipping channel_params_buf
// allocation unconditionally.
template <typename T, typename WeightT, typename StatType, typename IndexT,
          int VecSize>
__global__ void BatchNorm2dBackwardFusedSingleBlockKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const WeightT *__restrict__ weight, const StatType *__restrict__ save_mean,
    const StatType *__restrict__ save_invstd, T *__restrict__ grad_input,
    WeightT *__restrict__ grad_weight, WeightT *__restrict__ grad_bias,
    IndexT c, IndexT hw_vec, int hw_shift, IndexT m_vec, int64_t m) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const DoublePair total =
      ComputeChannelChunkBackwardSums<T, StatType, StatType, IndexT, VecSize>(
          grad_output, input, save_mean, ch, c, hw_vec, hw_shift, 0, m_vec);

  __shared__ StatType s_w_invstd;
  __shared__ StatType s_mean_dy;
  __shared__ StatType s_dot_p;
  if (threadIdx.x == 0) {
    const StatType invstd = save_invstd[ch];
    const StatType gamma =
        (weight != nullptr) ? Cast<StatType>(weight[ch]) : StatType(1);
    const StatType inv_m = StatType(1) / static_cast<StatType>(m);
    s_w_invstd = gamma * invstd;
    s_mean_dy = static_cast<StatType>(total.a) * inv_m;
    s_dot_p = static_cast<StatType>(total.b * static_cast<double>(invstd)) *
              invstd * inv_m;
    if (grad_weight != nullptr) {
      grad_weight[ch] = Cast<WeightT>(total.b * static_cast<double>(invstd));
    }
    if (grad_bias != nullptr) {
      grad_bias[ch] = Cast<WeightT>(total.a);
    }
  }
  __syncthreads();

  const StatType w_invstd = s_w_invstd;
  const StatType mean_dy = s_mean_dy;
  const StatType dot_p = s_dot_p;
  const StatType mean_val = save_mean[ch];

  using VecT = AlignedVector<T, VecSize>;
  const auto *dy_vecs = reinterpret_cast<const VecT *>(grad_output);
  const auto *x_vecs = reinterpret_cast<const VecT *>(input);
  auto *dx_vecs = reinterpret_cast<VecT *>(grad_input);
  for (IndexT vid = static_cast<IndexT>(threadIdx.x); vid < m_vec;
       vid += kStage1BlockSize) {
    const IndexT batch = (hw_shift >= 0) ? (vid >> hw_shift) : (vid / hw_vec);
    const IndexT spatial =
        (hw_shift >= 0) ? (vid & (hw_vec - 1)) : (vid % hw_vec);
    const IndexT off = (batch * c + ch) * hw_vec + spatial;
    const VecT dy_vec = dy_vecs[off];
    const VecT x_vec = x_vecs[off];
    VecT dx_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const StatType dy = Cast<StatType>(dy_vec.val[i]);
      const StatType xmu = Cast<StatType>(x_vec.val[i]) - mean_val;
      dx_vec.val[i] = Cast<T>(w_invstd * (dy - mean_dy - xmu * dot_p));
    }
    dx_vecs[off] = dx_vec;
  }
}

// 2D-grid Stage 1 backward reduction: grid = (C, spatial_blocks).
template <typename T, typename AccumT, typename MeanT, typename IndexT,
          int VecSize>
__global__ void BatchNorm2dBackwardReduceStage1Kernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const MeanT *__restrict__ mean_in, DoublePair *__restrict__ partials,
    IndexT c, IndexT hw_vec, int hw_shift, IndexT m_vec, int spatial_blocks) {
  const IndexT ch = static_cast<IndexT>(blockIdx.x);
  const int sb = blockIdx.y;
  const IndexT chunk_vec = (m_vec + spatial_blocks - 1) / spatial_blocks;
  const IndexT v_start = static_cast<IndexT>(sb) * chunk_vec;
  const IndexT v_end_raw = v_start + chunk_vec;
  const IndexT v_end = v_end_raw < m_vec ? v_end_raw : m_vec;

  const DoublePair reduced =
      ComputeChannelChunkBackwardSums<T, AccumT, MeanT, IndexT, VecSize>(
          grad_output, input, mean_in, ch, c, hw_vec, hw_shift, v_start, v_end);
  if (threadIdx.x == 0) {
    partials[static_cast<int64_t>(ch) * spatial_blocks + sb] = reduced;
  }
}

template <typename WeightT, typename StatType, typename InvStdOrVarT,
          bool kEvalFromRunning>
__global__ void BatchNorm2dBackwardReduceStage2Kernel(
    const DoublePair *__restrict__ partials, const WeightT *__restrict__ weight,
    const InvStdOrVarT *__restrict__ invstd_or_var, float eps,
    BackwardChannelParams<StatType> *__restrict__ channel_params,
    WeightT *__restrict__ grad_weight, WeightT *__restrict__ grad_bias,
    int64_t m, int spatial_blocks) {
  using BlockReduce = cub::BlockReduce<DoublePair, kStage2BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const DoublePair local = (threadIdx.x < spatial_blocks)
                               ? partials[ch * spatial_blocks + threadIdx.x]
                               : DoublePair{0.0, 0.0};
  const DoublePair total =
      BlockReduce(temp_storage).Reduce(local, DoublePairSumOp());
  if (threadIdx.x == 0) {
    WriteBackwardChannelOutputs<WeightT, StatType, InvStdOrVarT,
                                kEvalFromRunning>(
        total, ch, m, weight, invstd_or_var, eps, channel_params, grad_weight,
        grad_bias);
  }
}

template <typename T, typename WeightT, typename StatType,
          typename InvStdOrVarT, typename IndexT, int VecSize, bool kTraining>
__global__ void BatchNorm2dBackwardInputKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const WeightT *__restrict__ weight, const StatType *__restrict__ save_mean,
    const InvStdOrVarT *__restrict__ invstd_or_var, float eps,
    const BackwardChannelParams<StatType> *__restrict__ channel_params,
    const WeightT *__restrict__ grad_weight,
    const WeightT *__restrict__ grad_bias, StatType inv_m,
    T *__restrict__ grad_input, IndexT total_vecs, IndexT c, IndexT hw_vec) {
  using VecT = AlignedVector<T, VecSize>;
  const auto *dy_vecs = reinterpret_cast<const VecT *>(grad_output);
  const auto *x_vecs = reinterpret_cast<const VecT *>(input);
  auto *dx_vecs = reinterpret_cast<VecT *>(grad_input);
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    const IndexT ch = (vid / hw_vec) % c;
    const VecT dy_vec = dy_vecs[vid];
    VecT dx_vec;

    if constexpr (kTraining) {
      StatType w_invstd;
      StatType mean_dy;
      StatType dot_p;
      if (channel_params != nullptr) {
        const BackwardChannelParams<StatType> params = channel_params[ch];
        w_invstd = params.w_invstd;
        mean_dy = params.mean_dy;
        dot_p = params.dot_p;
      } else {
        const StatType gamma =
            (weight != nullptr) ? Cast<StatType>(weight[ch]) : StatType(1);
        const StatType invstd = Cast<StatType>(invstd_or_var[ch]);
        w_invstd = gamma * invstd;
        mean_dy = Cast<StatType>(grad_bias[ch]) * inv_m;
        dot_p = Cast<StatType>(grad_weight[ch]) * invstd * inv_m;
      }
      const StatType mean_val = save_mean[ch];
      const VecT x_vec = x_vecs[vid];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const StatType dy = Cast<StatType>(dy_vec.val[i]);
        const StatType xmu = Cast<StatType>(x_vec.val[i]) - mean_val;
        dx_vec.val[i] = Cast<T>(w_invstd * (dy - mean_dy - xmu * dot_p));
      }
    } else {
      const StatType gamma =
          (weight != nullptr) ? Cast<StatType>(weight[ch]) : StatType(1);
      const StatType invstd =
          ComputeEvalInvStd<StatType>(invstd_or_var[ch], eps);
      const StatType w_invstd = gamma * invstd;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dx_vec.val[i] = Cast<T>(w_invstd * Cast<StatType>(dy_vec.val[i]));
      }
    }
    dx_vecs[vid] = dx_vec;
  }
}

template <typename T, typename Fn>
void DispatchFloatOrSame(bool use_fp32, Fn &&fn) {
  if constexpr (std::is_same_v<T, float>) {
    (void)use_fp32;
    fn.template operator()<float>();
  } else if (use_fp32) {
    fn.template operator()<float>();
  } else {
    fn.template operator()<T>();
  }
}

template <typename T, typename StatType, typename RunningT>
void LaunchForwardStatsSingleBlock(const T *x_ptr, StatType *save_mean_ptr,
                                   StatType *save_invstd_ptr, RunningT *rm_ptr,
                                   RunningT *rv_ptr, int64_t *nbt_ptr,
                                   int64_t c, int64_t hw, int64_t m,
                                   int64_t total_elems, float momentum,
                                   float eps, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
    const int64_t m_vec = m / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dForwardStatsSingleBlockKernel<T, StatType, RunningT, IndexT,
                                               VecSize>
          <<<static_cast<unsigned int>(c), kStage1BlockSize, 0, stream>>>(
              x_ptr, save_mean_ptr, save_invstd_ptr, rm_ptr, rv_ptr, nbt_ptr,
              static_cast<IndexT>(c), static_cast<IndexT>(hw_vec), hw_shift,
              static_cast<IndexT>(m_vec), m, momentum, eps);
    });
  };
  if ((hw % kMaxVec == 0) && IsAligned16(x_ptr)) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename WeightT, typename StatType, typename RunningT>
void LaunchForwardFusedSingleBlock(const T *x_ptr, const WeightT *w_ptr,
                                   const WeightT *b_ptr,
                                   StatType *save_mean_ptr,
                                   StatType *save_invstd_ptr, RunningT *rm_ptr,
                                   RunningT *rv_ptr, int64_t *nbt_ptr, T *y_ptr,
                                   int64_t c, int64_t hw, int64_t m,
                                   int64_t total_elems, float momentum,
                                   float eps, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const bool can_vec =
      (hw % kMaxVec == 0) && IsAligned16(x_ptr) && IsAligned16(y_ptr);
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
    const int64_t m_vec = m / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dForwardFusedSingleBlockKernel<T, WeightT, StatType, RunningT,
                                               IndexT, VecSize>
          <<<static_cast<unsigned int>(c), kStage1BlockSize, 0, stream>>>(
              x_ptr, w_ptr, b_ptr, save_mean_ptr, save_invstd_ptr, rm_ptr,
              rv_ptr, nbt_ptr, y_ptr, static_cast<IndexT>(c),
              static_cast<IndexT>(hw_vec), hw_shift, static_cast<IndexT>(m_vec),
              m, momentum, eps);
    });
  };
  if (can_vec) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename InnerT>
void LaunchForwardStatsStage1(const T *x_ptr, WelfordData *partial_stats,
                              int64_t c, int64_t hw, int64_t m,
                              int64_t total_elems, int spatial_blocks,
                              cudaStream_t stream) {
  const dim3 grid1(static_cast<unsigned int>(c),
                   static_cast<unsigned int>(spatial_blocks));
  constexpr int kMaxVec = kVecSize<T>;
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
    const int64_t m_vec = m / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dForwardStatsStage1Kernel<T, InnerT, IndexT, VecSize>
          <<<grid1, kStage1BlockSize, 0, stream>>>(
              x_ptr, partial_stats, static_cast<IndexT>(c),
              static_cast<IndexT>(hw_vec), hw_shift, static_cast<IndexT>(m_vec),
              spatial_blocks);
    });
  };
  if ((hw % kMaxVec == 0) && IsAligned16(x_ptr)) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename WeightT, typename StatType, typename StatInT,
          bool kEvalFromRunning>
void LaunchForwardApply(const T *x_ptr, const WeightT *w_ptr,
                        const WeightT *b_ptr, const StatInT *mean_in,
                        const StatInT *invstd_or_var_in, T *y_ptr,
                        int64_t total_elems, int64_t c, int64_t hw, float eps,
                        cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const bool can_vec =
      (hw % kMaxVec == 0) && IsAligned16(x_ptr) && IsAligned16(y_ptr);
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    const dim3 block(ChooseBlockSize(static_cast<size_t>(total_vecs)));
    const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_vecs), block.x));
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dForwardApplyKernel<T, WeightT, StatType, StatInT, IndexT,
                                    VecSize, kEvalFromRunning>
          <<<grid, block, 0, stream>>>(
              x_ptr, w_ptr, b_ptr, mean_in, invstd_or_var_in, y_ptr,
              static_cast<IndexT>(total_vecs), static_cast<IndexT>(c),
              static_cast<IndexT>(hw_vec), eps);
    });
  };
  if (can_vec) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename WeightT, typename StatType, typename StatInT,
          bool kEvalFromRunning>
void LaunchBackwardReduce(const T *dy_ptr, const T *x_ptr, const WeightT *w_ptr,
                          const StatInT *mean_in,
                          const StatInT *invstd_or_var_in, float eps,
                          BackwardChannelParams<StatType> *channel_params,
                          WeightT *dw_ptr, WeightT *db_ptr, int64_t c,
                          int64_t hw, int64_t m, int64_t total_elems,
                          const Device &device, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const bool can_vec = (hw % kMaxVec == 0) && IsAligned16(dy_ptr) &&
                       (x_ptr == nullptr || IsAligned16(x_ptr));
  const int spatial_blocks =
      ComputeBatchNormSpatialBlocks(c, m, can_vec ? kMaxVec : 1);

  if (spatial_blocks == 1) {
    auto launch_single = [&]<int VecSize>() {
      const int64_t hw_vec = hw / VecSize;
      const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
      const int64_t m_vec = m / VecSize;
      const int64_t total_vecs = total_elems / VecSize;
      DispatchIndexType(total_vecs, [&]<typename IndexT>() {
        BatchNorm2dBackwardReduceSingleBlockKernel<
            T, WeightT, StatType, StatInT, IndexT, VecSize, kEvalFromRunning>
            <<<static_cast<unsigned int>(c), kStage1BlockSize, 0, stream>>>(
                dy_ptr, x_ptr, w_ptr, mean_in, invstd_or_var_in, eps,
                channel_params, dw_ptr, db_ptr, static_cast<IndexT>(c),
                static_cast<IndexT>(hw_vec), hw_shift,
                static_cast<IndexT>(m_vec), m);
      });
    };
    if (can_vec) {
      launch_single.template operator()<kMaxVec>();
    } else {
      launch_single.template operator()<1>();
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  Tensor partials_buf(std::vector<int64_t>{c * spatial_blocks * 2},
                      DataType::kFLOAT64, device);
  auto *partials = reinterpret_cast<DoublePair *>(partials_buf.DataPtr());
  const dim3 grid1(static_cast<unsigned int>(c),
                   static_cast<unsigned int>(spatial_blocks));

  auto launch_vec = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
    const int64_t m_vec = m / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dBackwardReduceStage1Kernel<T, StatType, StatInT, IndexT,
                                            VecSize>
          <<<grid1, kStage1BlockSize, 0, stream>>>(
              dy_ptr, x_ptr, mean_in, partials, static_cast<IndexT>(c),
              static_cast<IndexT>(hw_vec), hw_shift, static_cast<IndexT>(m_vec),
              spatial_blocks);
    });
  };
  if (can_vec) {
    launch_vec.template operator()<kMaxVec>();
  } else {
    launch_vec.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());

  BatchNorm2dBackwardReduceStage2Kernel<WeightT, StatType, StatInT,
                                        kEvalFromRunning>
      <<<static_cast<unsigned int>(c), kStage2BlockSize, 0, stream>>>(
          partials, w_ptr, invstd_or_var_in, eps, channel_params, dw_ptr,
          db_ptr, m, spatial_blocks);
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename WeightT, typename StatType>
void LaunchBackwardFusedSingleBlock(const T *dy_ptr, const T *x_ptr,
                                    const WeightT *w_ptr,
                                    const StatType *mean_ptr,
                                    const StatType *invstd_ptr, T *dx_ptr,
                                    WeightT *dw_ptr, WeightT *db_ptr, int64_t c,
                                    int64_t hw, int64_t m, int64_t total_elems,
                                    cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const bool can_vec = (hw % kMaxVec == 0) && IsAligned16(dy_ptr) &&
                       IsAligned16(dx_ptr) && IsAligned16(x_ptr);
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int hw_shift = Pow2ShiftOrNeg1(hw_vec);
    const int64_t m_vec = m / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dBackwardFusedSingleBlockKernel<T, WeightT, StatType, IndexT,
                                                VecSize>
          <<<static_cast<unsigned int>(c), kStage1BlockSize, 0, stream>>>(
              dy_ptr, x_ptr, w_ptr, mean_ptr, invstd_ptr, dx_ptr, dw_ptr,
              db_ptr, static_cast<IndexT>(c), static_cast<IndexT>(hw_vec),
              hw_shift, static_cast<IndexT>(m_vec), m);
    });
  };
  if (can_vec) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename WeightT, typename StatType,
          typename InvStdOrVarT, bool kTraining>
void LaunchBackwardInput(const T *dy_ptr, const T *x_ptr, const WeightT *w_ptr,
                         const StatType *mean_ptr,
                         const InvStdOrVarT *invstd_or_var_ptr, float eps,
                         const BackwardChannelParams<StatType> *channel_params,
                         const WeightT *dw_ptr, const WeightT *db_ptr,
                         StatType inv_m, T *dx_ptr, int64_t total_elems,
                         int64_t c, int64_t hw, cudaStream_t stream) {
  constexpr int kMaxVec = kVecSize<T>;
  const bool can_vec = (hw % kMaxVec == 0) && IsAligned16(dy_ptr) &&
                       IsAligned16(dx_ptr) &&
                       (!kTraining || IsAligned16(x_ptr));
  auto launch = [&]<int VecSize>() {
    const int64_t hw_vec = hw / VecSize;
    const int64_t total_vecs = total_elems / VecSize;
    const dim3 block(ChooseBlockSize(static_cast<size_t>(total_vecs)));
    const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_vecs), block.x));
    DispatchIndexType(total_vecs, [&]<typename IndexT>() {
      BatchNorm2dBackwardInputKernel<T, WeightT, StatType, InvStdOrVarT, IndexT,
                                     VecSize, kTraining>
          <<<grid, block, 0, stream>>>(
              dy_ptr, x_ptr, w_ptr, mean_ptr, invstd_or_var_ptr, eps,
              channel_params, dw_ptr, db_ptr, inv_m, dx_ptr,
              static_cast<IndexT>(total_vecs), static_cast<IndexT>(c),
              static_cast<IndexT>(hw_vec));
    });
  };
  if (can_vec) {
    launch.template operator()<kMaxVec>();
  } else {
    launch.template operator()<1>();
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float momentum, float eps) {
  CHECK_EQ(input->Dims().size(), 4u);
  const int64_t n = input->Dims()[0];
  const int64_t c = input->Dims()[1];
  const int64_t h = input->Dims()[2];
  const int64_t w = input->Dims()[3];
  const int64_t hw = h * w;
  const int64_t m = n * hw;
  const int64_t total_elems = n * c * hw;
  if (training) {
    CHECK_GT(m, 1);
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr);
  }
  if (num_batches_tracked != nullptr) {
    CHECK(num_batches_tracked->GetDevice() == input->GetDevice());
    CHECK(num_batches_tracked->Dtype() == DataType::kINT64);
    CHECK_EQ(num_batches_tracked->NumElements(), 1u);
  }

  const DataType dtype = input->Dtype();
  CHECK_EQ(weight != nullptr, bias != nullptr)
      << "BatchNorm2dForward requires weight and bias to both be set or both "
         "be null";
  if (weight != nullptr) {
    CHECK(weight->Dtype() == DataType::kFLOAT32 || weight->Dtype() == dtype);
  }
  if (bias != nullptr) {
    CHECK(bias->Dtype() == DataType::kFLOAT32 || bias->Dtype() == dtype);
    if (weight != nullptr) {
      CHECK(bias->Dtype() == weight->Dtype());
    }
  }
  const DataType stat_dtype =
      (dtype == DataType::kFLOAT64) ? DataType::kFLOAT64 : DataType::kFLOAT32;

  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  std::shared_ptr<Tensor> save_mean = nullptr;
  std::shared_ptr<Tensor> save_invstd = nullptr;
  if (training) {
    save_mean = std::make_shared<Tensor>(std::vector<int64_t>{c}, stat_dtype,
                                         input->GetDevice());
    save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{c}, stat_dtype,
                                           input->GetDevice());
  }

  const cudaStream_t stream = GetCudaStream(input->GetDevice());
  const bool weight_is_fp32 =
      (weight == nullptr || weight->Dtype() == DataType::kFLOAT32) &&
      (bias == nullptr || bias->Dtype() == DataType::kFLOAT32);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using StatType = StatT<T>;
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        auto *y_ptr = static_cast<T *>(output->DataPtr());
        auto *save_mean_ptr =
            save_mean ? static_cast<StatType *>(save_mean->DataPtr()) : nullptr;
        auto *save_invstd_ptr =
            save_invstd ? static_cast<StatType *>(save_invstd->DataPtr())
                        : nullptr;

        const bool running_use_fp32 =
            (running_mean == nullptr) ||
            (running_mean->Dtype() == DataType::kFLOAT32);

        if (training) {
          int64_t *nbt_ptr =
              (running_mean && num_batches_tracked)
                  ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
                  : nullptr;

          const int fwd_vec_size = ((hw % kVecSize<T> == 0) &&
                                    IsAligned16(x_ptr) && IsAligned16(y_ptr))
                                       ? kVecSize<T>
                                       : 1;
          const int spatial_blocks =
              ComputeBatchNormSpatialBlocks(c, m, fwd_vec_size);
          if (spatial_blocks == 1 && c >= kMinFusedSingleBlockChannels) {
            DispatchFloatOrSame<T>(weight_is_fp32, [&]<typename WeightT>() {
              const auto *w_ptr =
                  weight ? static_cast<const WeightT *>(weight->DataPtr())
                         : nullptr;
              const auto *b_ptr =
                  bias ? static_cast<const WeightT *>(bias->DataPtr())
                       : nullptr;
              DispatchFloatOrSame<T>(
                  running_use_fp32, [&]<typename RunningT>() {
                    auto *rm_ptr =
                        running_mean
                            ? static_cast<RunningT *>(running_mean->DataPtr())
                            : nullptr;
                    auto *rv_ptr =
                        running_var
                            ? static_cast<RunningT *>(running_var->DataPtr())
                            : nullptr;
                    LaunchForwardFusedSingleBlock<T, WeightT, StatType,
                                                  RunningT>(
                        x_ptr, w_ptr, b_ptr, save_mean_ptr, save_invstd_ptr,
                        rm_ptr, rv_ptr, nbt_ptr, y_ptr, c, hw, m, total_elems,
                        momentum, eps, stream);
                  });
            });
            return;
          }
          if (spatial_blocks == 1) {
            DispatchFloatOrSame<T>(running_use_fp32, [&]<typename RunningT>() {
              auto *rm_ptr =
                  running_mean
                      ? static_cast<RunningT *>(running_mean->DataPtr())
                      : nullptr;
              auto *rv_ptr =
                  running_var ? static_cast<RunningT *>(running_var->DataPtr())
                              : nullptr;
              LaunchForwardStatsSingleBlock<T, StatType, RunningT>(
                  x_ptr, save_mean_ptr, save_invstd_ptr, rm_ptr, rv_ptr,
                  nbt_ptr, c, hw, m, total_elems, momentum, eps, stream);
            });
          } else {
            // Allocate scratch via framework Tensor so memory stays tracked by
            // the framework allocator and is freed stream-ordered on
            // destruction.
            Tensor partial_stats_buf(
                std::vector<int64_t>{c * spatial_blocks * 3},
                DataType::kFLOAT64, input->GetDevice());
            auto *partial_stats =
                reinterpret_cast<WelfordData *>(partial_stats_buf.DataPtr());

            LaunchForwardStatsStage1<T, StatType>(x_ptr, partial_stats, c, hw,
                                                  m, total_elems,
                                                  spatial_blocks, stream);

            DispatchFloatOrSame<T>(running_use_fp32, [&]<typename RunningT>() {
              auto *rm_ptr =
                  running_mean
                      ? static_cast<RunningT *>(running_mean->DataPtr())
                      : nullptr;
              auto *rv_ptr =
                  running_var ? static_cast<RunningT *>(running_var->DataPtr())
                              : nullptr;
              BatchNorm2dForwardStatsStage2Kernel<StatType, RunningT>
                  <<<static_cast<unsigned int>(c), kStage2BlockSize, 0,
                     stream>>>(partial_stats, save_mean_ptr, save_invstd_ptr,
                               rm_ptr, rv_ptr, nbt_ptr, m, spatial_blocks,
                               momentum, eps);
            });
            CUDA_CHECK(cudaGetLastError());
          }
        }

        auto launch_apply = [&]<typename WeightT>() {
          const auto *w_ptr =
              weight ? static_cast<const WeightT *>(weight->DataPtr())
                     : nullptr;
          const auto *b_ptr =
              bias ? static_cast<const WeightT *>(bias->DataPtr()) : nullptr;
          if (training) {
            LaunchForwardApply<T, WeightT, StatType, StatType,
                               /*kEvalFromRunning=*/false>(
                x_ptr, w_ptr, b_ptr, save_mean_ptr, save_invstd_ptr, y_ptr,
                total_elems, c, hw, eps, stream);
          } else {
            DispatchFloatOrSame<T>(running_use_fp32, [&]<typename RunningT>() {
              LaunchForwardApply<T, WeightT, StatType, RunningT,
                                 /*kEvalFromRunning=*/true>(
                  x_ptr, w_ptr, b_ptr,
                  static_cast<const RunningT *>(running_mean->DataPtr()),
                  static_cast<const RunningT *>(running_var->DataPtr()), y_ptr,
                  total_elems, c, hw, eps, stream);
            });
          }
        };

        DispatchFloatOrSame<T>(weight_is_fp32, launch_apply);
      },
      "CUDA BatchNorm2dForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &running_mean,
                    const std::shared_ptr<Tensor> &running_var, bool training,
                    float eps, bool need_grad_input, bool need_grad_weight,
                    bool need_grad_bias) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  if (training) {
    CHECK(input != nullptr && save_mean != nullptr && save_invstd != nullptr);
    CHECK(grad_output->Dims() == input->Dims());
    CHECK(grad_output->Dtype() == input->Dtype());
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr);
    if (need_grad_weight) {
      CHECK(input != nullptr);
      CHECK(grad_output->Dims() == input->Dims());
      CHECK(grad_output->Dtype() == input->Dtype());
    }
  }

  const int64_t n = grad_output->Dims()[0];
  const int64_t c = grad_output->Dims()[1];
  const int64_t h = grad_output->Dims()[2];
  const int64_t w = grad_output->Dims()[3];
  const int64_t hw = h * w;
  const int64_t m = n * hw;
  const int64_t total_elems = n * c * hw;

  const DataType dtype = grad_output->Dtype();
  const DataType stat_dtype =
      (dtype == DataType::kFLOAT64) ? DataType::kFLOAT64 : DataType::kFLOAT32;
  const Device device = grad_output->GetDevice();
  std::shared_ptr<Tensor> grad_input =
      need_grad_input
          ? std::make_shared<Tensor>(grad_output->Dims(), dtype, device)
          : nullptr;
  const DataType weight_dtype = weight ? weight->Dtype() : dtype;
  if (weight != nullptr) {
    CHECK_EQ(weight->Dims().size(), 1u);
    CHECK_EQ(weight->Dims()[0], c);
    CHECK(weight_dtype == DataType::kFLOAT32 || weight_dtype == dtype);
  }
  std::shared_ptr<Tensor> grad_weight =
      need_grad_weight ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                  weight_dtype, device)
                       : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      need_grad_bias ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                weight_dtype, device)
                     : nullptr;

  if (!need_grad_input && !need_grad_weight && !need_grad_bias) {
    return {grad_input, grad_weight, grad_bias};
  }

  const cudaStream_t stream = GetCudaStream(device);
  const bool weight_is_fp32 = (weight_dtype == DataType::kFLOAT32);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using StatType = StatT<T>;
        const auto *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        const auto *x_ptr =
            input ? static_cast<const T *>(input->DataPtr()) : nullptr;
        auto *dx_ptr =
            grad_input ? static_cast<T *>(grad_input->DataPtr()) : nullptr;

        auto run_backward = [&]<typename WeightT>() {
          const auto *w_ptr =
              weight ? static_cast<const WeightT *>(weight->DataPtr())
                     : nullptr;
          auto *dw_ptr = grad_weight
                             ? static_cast<WeightT *>(grad_weight->DataPtr())
                             : nullptr;
          auto *db_ptr = grad_bias
                             ? static_cast<WeightT *>(grad_bias->DataPtr())
                             : nullptr;

          if (training) {
            const auto *mean_ptr =
                static_cast<const StatType *>(save_mean->DataPtr());
            const auto *invstd_ptr =
                static_cast<const StatType *>(save_invstd->DataPtr());

            if (need_grad_input && c >= kMinFusedSingleBlockChannels) {
              constexpr int kMaxVec = kVecSize<T>;
              const int bwd_vec_size =
                  ((hw % kMaxVec == 0) && IsAligned16(dy_ptr) &&
                   IsAligned16(dx_ptr) && IsAligned16(x_ptr))
                      ? kMaxVec
                      : 1;
              if (ComputeBatchNormSpatialBlocks(c, m, bwd_vec_size) == 1) {
                LaunchBackwardFusedSingleBlock<T, WeightT, StatType>(
                    dy_ptr, x_ptr, w_ptr, mean_ptr, invstd_ptr, dx_ptr, dw_ptr,
                    db_ptr, c, hw, m, total_elems, stream);
                return;
              }
            }

            const bool direct_from_grads = need_grad_input &&
                                           need_grad_weight && need_grad_bias &&
                                           std::is_same_v<WeightT, StatType>;
            std::optional<Tensor> channel_params_buf;
            BackwardChannelParams<StatType> *channel_params = nullptr;
            if (need_grad_input && !direct_from_grads) {
              channel_params_buf.emplace(std::vector<int64_t>{c * 3},
                                         stat_dtype, device);
              channel_params =
                  reinterpret_cast<BackwardChannelParams<StatType> *>(
                      channel_params_buf->DataPtr());
            }
            LaunchBackwardReduce<T, WeightT, StatType, StatType,
                                 /*kEvalFromRunning=*/false>(
                dy_ptr, x_ptr, w_ptr, mean_ptr, invstd_ptr, eps, channel_params,
                dw_ptr, db_ptr, c, hw, m, total_elems, device, stream);

            if (need_grad_input) {
              const StatType inv_m = StatType(1) / static_cast<StatType>(m);
              LaunchBackwardInput<T, WeightT, StatType, StatType,
                                  /*kTraining=*/true>(
                  dy_ptr, x_ptr, w_ptr, mean_ptr, invstd_ptr, eps,
                  channel_params, dw_ptr, db_ptr, inv_m, dx_ptr, total_elems, c,
                  hw, stream);
            }
            return;
          }

          const bool running_is_fp32 =
              running_mean->Dtype() == DataType::kFLOAT32;
          DispatchFloatOrSame<T>(running_is_fp32, [&]<typename RunningT>() {
            if (need_grad_weight || need_grad_bias) {
              LaunchBackwardReduce<T, WeightT, StatType, RunningT,
                                   /*kEvalFromRunning=*/true>(
                  dy_ptr, x_ptr, w_ptr,
                  static_cast<const RunningT *>(running_mean->DataPtr()),
                  static_cast<const RunningT *>(running_var->DataPtr()), eps,
                  /*channel_params=*/nullptr, dw_ptr, db_ptr, c, hw, m,
                  total_elems, device, stream);
            }
            if (need_grad_input) {
              LaunchBackwardInput<T, WeightT, StatType, RunningT,
                                  /*kTraining=*/false>(
                  dy_ptr, /*x_ptr=*/nullptr, w_ptr, /*mean_ptr=*/nullptr,
                  static_cast<const RunningT *>(running_var->DataPtr()), eps,
                  /*channel_params=*/nullptr, /*dw_ptr=*/nullptr,
                  /*db_ptr=*/nullptr, StatType(0), dx_ptr, total_elems, c, hw,
                  stream);
            }
          });
        };

        DispatchFloatOrSame<T>(weight_is_fp32, run_backward);
      },
      "CUDA BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
