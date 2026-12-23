#include <algorithm>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#ifdef USE_CUDNN_VISION
#include "infini_train/include/common/cuda/common_cuda.h"

#include "infini_train/src/core/runtime/cuda/vision_cudnn.h"
#endif

namespace infini_train::kernels::cuda {

namespace {

constexpr int kReduceBlockSize = 256;
constexpr int kApplyBlockSize = 256;
constexpr int kMaxSplits = 32;
constexpr int64_t kMinElemsPerSplit = 8192;
constexpr int kTargetBlocks = 1024;
constexpr int kChunkElems = 64;

#ifdef USE_CUDNN_VISION
__global__ void IncrementBatchCount(int64_t *counter) { ++*counter; }
#endif

template <typename T, int kVec>
struct alignas(16) VecPack {
  T val[kVec];
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

template <typename T>
constexpr int VecShift() {
  if constexpr (sizeof(T) == 2) {
    return 3;
  } else if constexpr (sizeof(T) == 4) {
    return 2;
  } else {
    return 0;
  }
}

int Log2IfPowerOfTwo(int64_t v) {
  if (v <= 0 || (v & (v - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while ((int64_t{1} << shift) < v) {
    ++shift;
  }
  return shift;
}

int ChooseNumSplits(int64_t c, int64_t m) {
  if (c <= 0 || m <= kMinElemsPerSplit || (c >= 192 && m <= 16384)) {
    return 1;
  }
  const int by_work = static_cast<int>(std::min<int64_t>(
      kMaxSplits, std::max<int64_t>(1, m / kMinElemsPerSplit)));
  const int by_sm = static_cast<int>((kTargetBlocks + c - 1) / c);
  return std::max(1, std::min(by_work, by_sm));
}

struct WelfordData {
  double count;
  double mean;
  double m2;
};

struct WelfordCombineOp {
  __device__ __forceinline__ WelfordData
  operator()(const WelfordData &a, const WelfordData &b) const {
    if (a.count == 0.0) {
      return b;
    }
    if (b.count == 0.0) {
      return a;
    }
    const double total = a.count + b.count;
    const double delta = b.mean - a.mean;
    const double mean = a.mean + delta * (b.count / total);
    const double m2 = a.m2 + b.m2 + delta * delta * (a.count * b.count / total);
    return WelfordData{total, mean, m2};
  }
};

struct DoublePair {
  double first;
  double second;
};

struct DoublePairSumOp {
  __device__ __forceinline__ DoublePair operator()(const DoublePair &a,
                                                   const DoublePair &b) const {
    return DoublePair{a.first + b.first, a.second + b.second};
  }
};

template <typename TStat>
__device__ __forceinline__ void FinalizeChannelStats(
    const WelfordData &total_w, int64_t ch, int64_t m,
    TStat *__restrict__ running_mean, TStat *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, bool update_running_stats, float momentum,
    float eps) {
  const double mean_d = total_w.mean;
  const double var_biased = total_w.m2 / static_cast<double>(m);
  const float mean_val = static_cast<float>(mean_d);
  const float invstd_val = rsqrtf(static_cast<float>(var_biased) + eps);
  save_mean[ch] = mean_val;
  save_invstd[ch] = invstd_val;
  if (update_running_stats) {
    const double var_unbiased =
        m > 1 ? total_w.m2 / static_cast<double>(m - 1) : 0.0;
    const double mom = static_cast<double>(momentum);
    const double prev_mean =
        static_cast<double>(common::cuda::Cast<float>(running_mean[ch]));
    const double prev_var =
        static_cast<double>(common::cuda::Cast<float>(running_var[ch]));
    running_mean[ch] = common::cuda::Cast<TStat>(
        static_cast<float>((1.0 - mom) * prev_mean + mom * mean_d));
    running_var[ch] = common::cuda::Cast<TStat>(
        static_cast<float>((1.0 - mom) * prev_var + mom * var_unbiased));
    if (ch == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
  }
}

// Single-pass Split-N shifted-variance forward statistics kernel.
// Grid: (C, num_splits), Block: kBlockSize.
// Uses a block-shared shift so BlockReduce only performs FP64 additions (zero
// FP64 divisions in the inner loop and reduction tree), converting to
// WelfordData once on thread 0.
template <int kBlockSize, typename T, typename TStat>
__global__ void BatchNorm2dForwardStatsKernel(
    const T *__restrict__ input, TStat *__restrict__ running_mean,
    TStat *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    WelfordData *__restrict__ partial_welford, int64_t n, int64_t c, int64_t hw,
    int hw_log2, int num_splits, bool update_running_stats, float momentum,
    float eps) {
  using BlockReduce = cub::BlockReduce<DoublePair, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float block_shift;

  const int64_t ch = blockIdx.x;
  const int split = blockIdx.y;
  const int64_t m = n * hw;
  const int64_t split_size = (m + num_splits - 1) / num_splits;
  const int64_t start = static_cast<int64_t>(split) * split_size;
  const int64_t end = start + split_size < m ? start + split_size : m;
  const int64_t hw_mask = hw_log2 >= 0 ? ((int64_t{1} << hw_log2) - 1) : 0;

  if (threadIdx.x == 0) {
    if (start < end) {
      int64_t ni0 = 0;
      int64_t sp0 = 0;
      if (hw_log2 >= 0) {
        ni0 = start >> hw_log2;
        sp0 = start & hw_mask;
      } else {
        ni0 = start / hw;
        sp0 = start - ni0 * hw;
      }
      block_shift = common::cuda::Cast<float>(input[(ni0 * c + ch) * hw + sp0]);
    } else {
      block_shift = 0.0f;
    }
  }
  __syncthreads();
  const float shift = block_shift;

  double total_d = 0.0;
  double total_d2 = 0.0;
  float chunk_d = 0.0f;
  float chunk_d2 = 0.0f;
  int chunk_cnt = 0;

  for (int64_t idx = start + threadIdx.x; idx < end; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp = 0;
    if (hw_log2 >= 0) {
      ni = idx >> hw_log2;
      sp = idx & hw_mask;
    } else {
      ni = idx / hw;
      sp = idx - ni * hw;
    }
    const float d =
        common::cuda::Cast<float>(input[(ni * c + ch) * hw + sp]) - shift;
    chunk_d += d;
    chunk_d2 = fmaf(d, d, chunk_d2);
    ++chunk_cnt;
    if (chunk_cnt == kChunkElems) {
      total_d += static_cast<double>(chunk_d);
      total_d2 += static_cast<double>(chunk_d2);
      chunk_d = 0.0f;
      chunk_d2 = 0.0f;
      chunk_cnt = 0;
    }
  }
  if (chunk_cnt > 0) {
    total_d += static_cast<double>(chunk_d);
    total_d2 += static_cast<double>(chunk_d2);
  }

  const DoublePair reduced =
      BlockReduce(temp_storage)
          .Reduce(DoublePair{total_d, total_d2}, DoublePairSumOp());
  if (threadIdx.x == 0) {
    const int64_t split_elems = start < end ? (end - start) : 0;
    WelfordData block_w{0.0, 0.0, 0.0};
    if (split_elems > 0) {
      const double cnt_d = static_cast<double>(split_elems);
      const double mean_d = static_cast<double>(shift) + reduced.first / cnt_d;
      double m2_d = reduced.second - (reduced.first * reduced.first) / cnt_d;
      if (m2_d < 0.0) {
        m2_d = 0.0;
      }
      block_w = WelfordData{cnt_d, mean_d, m2_d};
    }
    if (num_splits == 1) {
      FinalizeChannelStats(block_w, ch, m, running_mean, running_var,
                           num_batches_tracked, save_mean, save_invstd,
                           update_running_stats, momentum, eps);
    } else {
      partial_welford[ch * num_splits + split] = block_w;
    }
  }
}

// Vectorized 128-bit single-pass Split-N shifted-variance forward statistics
// kernel. Used when hw % kVec == 0 and input is 16-byte aligned.
template <int kBlockSize, typename T, typename TStat, int kVec>
__global__ void BatchNorm2dForwardStatsVecKernel(
    const VecPack<T, kVec> *__restrict__ input,
    TStat *__restrict__ running_mean, TStat *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, WelfordData *__restrict__ partial_welford,
    int64_t n, int64_t c, int64_t hw_vec, int hw_vec_log2, int64_t m,
    int num_splits, bool update_running_stats, float momentum, float eps) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ double warp_d[kNumWarps];
  __shared__ double warp_d2[kNumWarps];
  __shared__ float block_shift;

  const int64_t ch = blockIdx.x;
  const int split = blockIdx.y;
  const int64_t m_vec = n * hw_vec;
  const int64_t split_size = (m_vec + num_splits - 1) / num_splits;
  const int64_t start = static_cast<int64_t>(split) * split_size;
  const int64_t end = start + split_size < m_vec ? start + split_size : m_vec;
  const int64_t hw_mask =
      hw_vec_log2 >= 0 ? ((int64_t{1} << hw_vec_log2) - 1) : 0;

  if (threadIdx.x == 0) {
    if (start < end) {
      int64_t ni0 = 0;
      int64_t sp0 = 0;
      if (hw_vec_log2 >= 0) {
        ni0 = start >> hw_vec_log2;
        sp0 = start & hw_mask;
      } else {
        ni0 = start / hw_vec;
        sp0 = start - ni0 * hw_vec;
      }
      const auto first_pack = input[(ni0 * c + ch) * hw_vec + sp0];
      block_shift = common::cuda::Cast<float>(first_pack.val[0]);
    } else {
      block_shift = 0.0f;
    }
  }
  __syncthreads();
  const float shift = block_shift;

  float sum_d = 0.0f;
  float sum_d2 = 0.0f;
  for (int64_t idx = start + threadIdx.x; idx < end; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp_vec = 0;
    if (hw_vec_log2 >= 0) {
      ni = idx >> hw_vec_log2;
      sp_vec = idx & hw_mask;
    } else {
      ni = idx / hw_vec;
      sp_vec = idx - ni * hw_vec;
    }
    const auto pack = input[(ni * c + ch) * hw_vec + sp_vec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float d = common::cuda::Cast<float>(pack.val[i]) - shift;
      sum_d += d;
      sum_d2 = fmaf(d, d, sum_d2);
    }
  }

  // Fast warp-level FP32 shuffle reduction + FP64 cross-warp merge avoids
  // 1/64-rate FP64 warp reductions on consumer Blackwell/Ada GPUs.
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_d += __shfl_down_sync(0xffffffffu, sum_d, offset);
    sum_d2 += __shfl_down_sync(0xffffffffu, sum_d2, offset);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) {
    warp_d[warp_id] = static_cast<double>(sum_d);
    warp_d2[warp_id] = static_cast<double>(sum_d2);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double red_d = 0.0;
    double red_d2 = 0.0;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      red_d += warp_d[w];
      red_d2 += warp_d2[w];
    }
    const DoublePair reduced{red_d, red_d2};
    const int64_t split_elems = start < end ? (end - start) * kVec : 0;
    WelfordData block_w{0.0, 0.0, 0.0};
    if (split_elems > 0) {
      const double cnt_d = static_cast<double>(split_elems);
      const double mean_d = static_cast<double>(shift) + reduced.first / cnt_d;
      double m2_d = reduced.second - (reduced.first * reduced.first) / cnt_d;
      if (m2_d < 0.0) {
        m2_d = 0.0;
      }
      block_w = WelfordData{cnt_d, mean_d, m2_d};
    }
    if (num_splits == 1) {
      FinalizeChannelStats(block_w, ch, m, running_mean, running_var,
                           num_batches_tracked, save_mean, save_invstd,
                           update_running_stats, momentum, eps);
    } else {
      partial_welford[ch * num_splits + split] = block_w;
    }
  }
}

// Phase 2 merge for Split-N Welford forward statistics.
// Grid: C, Block: kMaxSplits (32).
template <typename TStat>
__global__ void BatchNorm2dForwardStatsMergeKernel(
    const WelfordData *__restrict__ partial_welford,
    TStat *__restrict__ running_mean, TStat *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t m, int num_splits,
    bool update_running_stats, float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<WelfordData, kMaxSplits>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const WelfordData val = threadIdx.x < num_splits
                              ? partial_welford[ch * num_splits + threadIdx.x]
                              : WelfordData{0.0, 0.0, 0.0};
  const WelfordData total =
      BlockReduce(temp_storage).Reduce(val, WelfordCombineOp());
  if (threadIdx.x == 0) {
    FinalizeChannelStats(total, ch, m, running_mean, running_var,
                         num_batches_tracked, save_mean, save_invstd,
                         update_running_stats, momentum, eps);
  }
}

// Eval-mode lightweight kernel to materialize save_mean / save_invstd.
template <typename TStat>
__global__ void BatchNorm2dEvalStatsKernel(
    const TStat *__restrict__ running_mean,
    const TStat *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t c, float eps) {
  const int64_t ch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch >= c) {
    return;
  }
  save_mean[ch] = common::cuda::Cast<float>(running_mean[ch]);
  save_invstd[ch] = rsqrtf(common::cuda::Cast<float>(running_var[ch]) + eps);
}

// Fused training-mode activation helpers (0 = None, 1 = ReLU, 2 = ReLU6).
// Quantizes y_bn through Cast<T> before thresholding so BF16/FP16 masks match
// unfused BatchNorm2d -> ReLU/ReLU6 bit-for-bit.
template <int kAct, typename T>
__device__ __forceinline__ T ApplyFusedActForward(float y_bn) {
  const T y_q = common::cuda::Cast<T>(y_bn);
  if constexpr (kAct == 0) {
    return y_q;
  } else {
    const float yf = common::cuda::Cast<float>(y_q);
    if constexpr (kAct == 1) {
      return yf > 0.0f ? y_q : common::cuda::Cast<T>(0.0f);
    } else {
      const float clamped = yf <= 0.0f ? 0.0f : (yf >= 6.0f ? 6.0f : yf);
      return common::cuda::Cast<T>(clamped);
    }
  }
}

template <int kAct, typename T>
__device__ __forceinline__ float MaskFusedActBackward(float dy, float x_val,
                                                      float mean_val,
                                                      float scale, float beta) {
  if constexpr (kAct == 0) {
    return dy;
  } else {
    const float y_q = common::cuda::Cast<float>(
        common::cuda::Cast<T>(fmaf(x_val - mean_val, scale, beta)));
    if constexpr (kAct == 1) {
      return y_q > 0.0f ? dy : 0.0f;
    } else {
      return (y_q > 0.0f && y_q < 6.0f) ? dy : 0.0f;
    }
  }
}

// Full-grid coalesced forward normalize + affine (+ optional fused activation).
template <typename T, typename TParam, int kAct = 0>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ input, const TParam *__restrict__ weight,
    const TParam *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output,
    int64_t total, int64_t c, int64_t hw, int hw_log2, int c_log2) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = hw_log2 >= 0 ? (idx >> hw_log2) : (idx / hw);
  const int64_t ch =
      c_log2 >= 0 ? (plane & ((int64_t{1} << c_log2) - 1)) : (plane % c);

  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  const float gamma =
      weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
  const float beta =
      bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  const float scale = gamma * invstd_val;
  const float x = common::cuda::Cast<float>(input[idx]);
  output[idx] = ApplyFusedActForward<kAct, T>(fmaf(x - mean_val, scale, beta));
}

// Vectorized 128-bit full-grid forward normalize + affine (+ optional fused
// activation) kernel for FP32, FP16, and BF16 when hw is a multiple of kVec.
template <typename T, typename TParam, int kVec, int kAct = 0>
__global__ void BatchNorm2dForwardApplyVecKernel(
    const VecPack<T, kVec> *__restrict__ input,
    const TParam *__restrict__ weight, const TParam *__restrict__ bias,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    VecPack<T, kVec> *__restrict__ output, int64_t total_vec, int64_t c,
    int64_t hw_vec, int hw_vec_log2, int c_log2) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  const int64_t plane =
      hw_vec_log2 >= 0 ? (idx >> hw_vec_log2) : (idx / hw_vec);
  const int64_t ch =
      c_log2 >= 0 ? (plane & ((int64_t{1} << c_log2) - 1)) : (plane % c);

  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  const float gamma =
      weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
  const float beta =
      bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  const float scale = gamma * invstd_val;

  const auto in_pack = input[idx];
  VecPack<T, kVec> out_pack;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float x = common::cuda::Cast<float>(in_pack.val[i]);
    out_pack.val[i] =
        ApplyFusedActForward<kAct, T>(fmaf(x - mean_val, scale, beta));
  }
  output[idx] = out_pack;
}

// Phase 1 Split-N backward reduction kernel: computes sum(dy) and
// sum(dy * (x - mean)) per (channel, split) with optional fused activation.
template <int kBlockSize, typename T, typename TParam, int kAct = 0>
__global__ void BatchNorm2dBackwardReduceKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const TParam *__restrict__ weight, const TParam *__restrict__ bias,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    TParam *__restrict__ grad_weight, TParam *__restrict__ grad_bias,
    float *__restrict__ sum_dy_out, float *__restrict__ sum_dy_xhat_out,
    DoublePair *__restrict__ partial_sums, int64_t n, int64_t c, int64_t hw,
    int hw_log2, int num_splits) {
  using BlockReduce = cub::BlockReduce<DoublePair, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const int split = blockIdx.y;
  const int64_t m = n * hw;
  const int64_t split_size = (m + num_splits - 1) / num_splits;
  const int64_t start = static_cast<int64_t>(split) * split_size;
  const int64_t end = start + split_size < m ? start + split_size : m;
  const int64_t hw_mask = hw_log2 >= 0 ? ((int64_t{1} << hw_log2) - 1) : 0;

  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  float scale = 0.0f;
  float beta = 0.0f;
  if constexpr (kAct != 0) {
    const float gamma =
        weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
    beta = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
    scale = gamma * invstd_val;
  }

  double total_dy = 0.0;
  double total_dy_xc = 0.0;
  float chunk_dy = 0.0f;
  float chunk_dy_xc = 0.0f;
  int chunk_cnt = 0;

  for (int64_t idx = start + threadIdx.x; idx < end; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp = 0;
    if (hw_log2 >= 0) {
      ni = idx >> hw_log2;
      sp = idx & hw_mask;
    } else {
      ni = idx / hw;
      sp = idx - ni * hw;
    }
    const int64_t offset = (ni * c + ch) * hw + sp;
    const float x_val = common::cuda::Cast<float>(input[offset]);
    const float dy = MaskFusedActBackward<kAct, T>(
        common::cuda::Cast<float>(grad_output[offset]), x_val, mean_val, scale,
        beta);
    const float xc = x_val - mean_val;
    chunk_dy += dy;
    chunk_dy_xc = fmaf(dy, xc, chunk_dy_xc);
    ++chunk_cnt;
    if (chunk_cnt == kChunkElems) {
      total_dy += static_cast<double>(chunk_dy);
      total_dy_xc += static_cast<double>(chunk_dy_xc);
      chunk_dy = 0.0f;
      chunk_dy_xc = 0.0f;
      chunk_cnt = 0;
    }
  }
  if (chunk_cnt > 0) {
    total_dy += static_cast<double>(chunk_dy);
    total_dy_xc += static_cast<double>(chunk_dy_xc);
  }

  const DoublePair reduced =
      BlockReduce(temp_storage)
          .Reduce(DoublePair{total_dy, total_dy_xc}, DoublePairSumOp());
  if (threadIdx.x == 0) {
    if (num_splits == 1) {
      const float sum_dy_f = static_cast<float>(reduced.first);
      const float sum_dy_xhat_f =
          static_cast<float>(reduced.second * static_cast<double>(invstd_val));
      sum_dy_out[ch] = sum_dy_f;
      sum_dy_xhat_out[ch] = sum_dy_xhat_f;
      if (grad_weight != nullptr) {
        grad_weight[ch] = common::cuda::Cast<TParam>(sum_dy_xhat_f);
      }
      if (grad_bias != nullptr) {
        grad_bias[ch] = common::cuda::Cast<TParam>(sum_dy_f);
      }
    } else {
      partial_sums[ch * num_splits + split] = reduced;
    }
  }
}

// Vectorized 128-bit Split-N backward reduction kernel (+ optional fused act).
template <int kBlockSize, typename T, typename TParam, int kVec, int kAct = 0>
__global__ void BatchNorm2dBackwardReduceVecKernel(
    const VecPack<T, kVec> *__restrict__ grad_output,
    const VecPack<T, kVec> *__restrict__ input,
    const TParam *__restrict__ weight, const TParam *__restrict__ bias,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    TParam *__restrict__ grad_weight, TParam *__restrict__ grad_bias,
    float *__restrict__ sum_dy_out, float *__restrict__ sum_dy_xhat_out,
    DoublePair *__restrict__ partial_sums, int64_t n, int64_t c, int64_t hw_vec,
    int hw_vec_log2, int num_splits) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ double warp_dy[kNumWarps];
  __shared__ double warp_dy_xc[kNumWarps];

  const int64_t ch = blockIdx.x;
  const int split = blockIdx.y;
  const int64_t m_vec = n * hw_vec;
  const int64_t split_size = (m_vec + num_splits - 1) / num_splits;
  const int64_t start = static_cast<int64_t>(split) * split_size;
  const int64_t end = start + split_size < m_vec ? start + split_size : m_vec;
  const int64_t hw_mask =
      hw_vec_log2 >= 0 ? ((int64_t{1} << hw_vec_log2) - 1) : 0;

  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  float scale = 0.0f;
  float beta = 0.0f;
  if constexpr (kAct != 0) {
    const float gamma =
        weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
    beta = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
    scale = gamma * invstd_val;
  }

  float sum_dy = 0.0f;
  float sum_dy_xc = 0.0f;
  for (int64_t idx = start + threadIdx.x; idx < end; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp_vec = 0;
    if (hw_vec_log2 >= 0) {
      ni = idx >> hw_vec_log2;
      sp_vec = idx & hw_mask;
    } else {
      ni = idx / hw_vec;
      sp_vec = idx - ni * hw_vec;
    }
    const int64_t offset = (ni * c + ch) * hw_vec + sp_vec;
    const auto dy_pack = grad_output[offset];
    const auto x_pack = input[offset];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float x_val = common::cuda::Cast<float>(x_pack.val[i]);
      const float dy = MaskFusedActBackward<kAct, T>(
          common::cuda::Cast<float>(dy_pack.val[i]), x_val, mean_val, scale,
          beta);
      const float xc = x_val - mean_val;
      sum_dy += dy;
      sum_dy_xc = fmaf(dy, xc, sum_dy_xc);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_dy += __shfl_down_sync(0xffffffffu, sum_dy, offset);
    sum_dy_xc += __shfl_down_sync(0xffffffffu, sum_dy_xc, offset);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) {
    warp_dy[warp_id] = static_cast<double>(sum_dy);
    warp_dy_xc[warp_id] = static_cast<double>(sum_dy_xc);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double red_dy = 0.0;
    double red_dy_xc = 0.0;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      red_dy += warp_dy[w];
      red_dy_xc += warp_dy_xc[w];
    }
    const DoublePair reduced{red_dy, red_dy_xc};
    if (num_splits == 1) {
      const float sum_dy_f = static_cast<float>(reduced.first);
      const float sum_dy_xhat_f =
          static_cast<float>(reduced.second * static_cast<double>(invstd_val));
      sum_dy_out[ch] = sum_dy_f;
      sum_dy_xhat_out[ch] = sum_dy_xhat_f;
      if (grad_weight != nullptr) {
        grad_weight[ch] = common::cuda::Cast<TParam>(sum_dy_xhat_f);
      }
      if (grad_bias != nullptr) {
        grad_bias[ch] = common::cuda::Cast<TParam>(sum_dy_f);
      }
    } else {
      partial_sums[ch * num_splits + split] = reduced;
    }
  }
}

// Phase 2 merge for Split-N backward reduction.
// Grid: C, Block: kMaxSplits (32).
template <typename TParam>
__global__ void BatchNorm2dBackwardReduceMergeKernel(
    const DoublePair *__restrict__ partial_sums,
    const float *__restrict__ save_invstd, TParam *__restrict__ grad_weight,
    TParam *__restrict__ grad_bias, float *__restrict__ sum_dy_out,
    float *__restrict__ sum_dy_xhat_out, int num_splits) {
  using BlockReduce = cub::BlockReduce<DoublePair, kMaxSplits>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const DoublePair val = threadIdx.x < num_splits
                             ? partial_sums[ch * num_splits + threadIdx.x]
                             : DoublePair{0.0, 0.0};
  const DoublePair total =
      BlockReduce(temp_storage).Reduce(val, DoublePairSumOp());
  if (threadIdx.x == 0) {
    const float sum_dy_f = static_cast<float>(total.first);
    const float sum_dy_xhat_f =
        static_cast<float>(total.second * static_cast<double>(save_invstd[ch]));
    sum_dy_out[ch] = sum_dy_f;
    sum_dy_xhat_out[ch] = sum_dy_xhat_f;
    if (grad_weight != nullptr) {
      grad_weight[ch] = common::cuda::Cast<TParam>(sum_dy_xhat_f);
    }
    if (grad_bias != nullptr) {
      grad_bias[ch] = common::cuda::Cast<TParam>(sum_dy_f);
    }
  }
}

// Full-grid coalesced backward grad_input kernel (+ optional fused activation).
template <typename T, typename TParam, int kAct = 0>
__global__ void BatchNorm2dBackwardApplyKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const TParam *__restrict__ weight, const TParam *__restrict__ bias,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ sum_dy, const float *__restrict__ sum_dy_xhat,
    T *__restrict__ grad_input, int64_t total, int64_t c, int64_t hw,
    int hw_log2, int c_log2, float inv_m, bool use_batch_stats) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = hw_log2 >= 0 ? (idx >> hw_log2) : (idx / hw);
  const int64_t ch =
      c_log2 >= 0 ? (plane & ((int64_t{1} << c_log2) - 1)) : (plane % c);

  const float gamma =
      weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
  const float invstd_val = save_invstd[ch];
  const float scale = gamma * invstd_val;
  float beta = 0.0f;
  if constexpr (kAct != 0) {
    beta = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  }

  float dx = 0.0f;
  if (use_batch_stats) {
    const float mean_val = save_mean[ch];
    const float mean_dy = sum_dy[ch] * inv_m;
    const float mean_dy_xhat = sum_dy_xhat[ch] * inv_m;
    const float x = common::cuda::Cast<float>(input[idx]);
    const float dy = MaskFusedActBackward<kAct, T>(
        common::cuda::Cast<float>(grad_output[idx]), x, mean_val, scale, beta);
    const float b = -scale * invstd_val * mean_dy_xhat;
    const float c0 = -scale * mean_dy;
    dx = fmaf(scale, dy, fmaf(b, x - mean_val, c0));
  } else {
    float dy = common::cuda::Cast<float>(grad_output[idx]);
    if constexpr (kAct != 0) {
      const float mean_val = save_mean[ch];
      const float x = common::cuda::Cast<float>(input[idx]);
      dy = MaskFusedActBackward<kAct, T>(dy, x, mean_val, scale, beta);
    }
    dx = dy * scale;
  }
  grad_input[idx] = common::cuda::Cast<T>(dx);
}

// Vectorized 128-bit full-grid backward grad_input kernel (+ optional fused
// activation) for FP32, FP16, and BF16 when hw is a multiple of kVec.
template <typename T, typename TParam, int kVec, int kAct = 0>
__global__ void BatchNorm2dBackwardApplyVecKernel(
    const VecPack<T, kVec> *__restrict__ grad_output,
    const VecPack<T, kVec> *__restrict__ input,
    const TParam *__restrict__ weight, const TParam *__restrict__ bias,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ sum_dy, const float *__restrict__ sum_dy_xhat,
    VecPack<T, kVec> *__restrict__ grad_input, int64_t total_vec, int64_t c,
    int64_t hw_vec, int hw_vec_log2, int c_log2, float inv_m,
    bool use_batch_stats) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  const int64_t plane =
      hw_vec_log2 >= 0 ? (idx >> hw_vec_log2) : (idx / hw_vec);
  const int64_t ch =
      c_log2 >= 0 ? (plane & ((int64_t{1} << c_log2) - 1)) : (plane % c);

  const float gamma =
      weight != nullptr ? common::cuda::Cast<float>(weight[ch]) : 1.0f;
  const float invstd_val = save_invstd[ch];
  const float scale = gamma * invstd_val;
  float beta = 0.0f;
  if constexpr (kAct != 0) {
    beta = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  }
  const auto dy_pack = grad_output[idx];
  VecPack<T, kVec> dx_pack;

  if (use_batch_stats) {
    const float mean_val = save_mean[ch];
    const float mean_dy = sum_dy[ch] * inv_m;
    const float mean_dy_xhat = sum_dy_xhat[ch] * inv_m;
    const float b = -scale * invstd_val * mean_dy_xhat;
    const float c0 = -scale * mean_dy;
    const auto x_pack = input[idx];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float x = common::cuda::Cast<float>(x_pack.val[i]);
      const float dy = MaskFusedActBackward<kAct, T>(
          common::cuda::Cast<float>(dy_pack.val[i]), x, mean_val, scale, beta);
      dx_pack.val[i] =
          common::cuda::Cast<T>(fmaf(scale, dy, fmaf(b, x - mean_val, c0)));
    }
  } else {
    if constexpr (kAct != 0) {
      const float mean_val = save_mean[ch];
      const auto x_pack = input[idx];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float x = common::cuda::Cast<float>(x_pack.val[i]);
        const float dy = MaskFusedActBackward<kAct, T>(
            common::cuda::Cast<float>(dy_pack.val[i]), x, mean_val, scale,
            beta);
        dx_pack.val[i] = common::cuda::Cast<T>(dy * scale);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float dy = common::cuda::Cast<float>(dy_pack.val[i]);
        dx_pack.val[i] = common::cuda::Cast<T>(dy * scale);
      }
    }
  }
  grad_input[idx] = dx_pack;
}

template <typename T, typename TStat>
void LaunchForwardStats(const Tensor &input,
                        const std::shared_ptr<Tensor> &running_mean,
                        const std::shared_ptr<Tensor> &running_var,
                        const std::shared_ptr<Tensor> &num_batches_tracked,
                        Tensor &save_mean, Tensor &save_invstd,
                        WelfordData *partial_ptr, int64_t n, int64_t c,
                        int64_t hw, int hw_log2, int64_t m, int num_splits,
                        bool update_running_stats, float momentum, float eps,
                        cudaStream_t stream) {
  auto *rm_ptr = running_mean != nullptr
                     ? static_cast<TStat *>(running_mean->DataPtr())
                     : nullptr;
  auto *rv_ptr = running_var != nullptr
                     ? static_cast<TStat *>(running_var->DataPtr())
                     : nullptr;
  auto *nbt_ptr = num_batches_tracked != nullptr
                      ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
                      : nullptr;
  const dim3 grid(static_cast<unsigned int>(c),
                  static_cast<unsigned int>(num_splits));

  constexpr int kVec = static_cast<int>(16 / sizeof(T));
  constexpr int kShift = VecShift<T>();
  if constexpr (kVec >= 4) {
    if ((hw % kVec) == 0 && IsAligned16(input.DataPtr())) {
      const int64_t hw_vec = hw / kVec;
      const int hw_vec_log2 = hw_log2 >= kShift ? (hw_log2 - kShift) : -1;
      BatchNorm2dForwardStatsVecKernel<kReduceBlockSize, T, TStat, kVec>
          <<<grid, kReduceBlockSize, 0, stream>>>(
              static_cast<const VecPack<T, kVec> *>(input.DataPtr()), rm_ptr,
              rv_ptr, nbt_ptr, static_cast<float *>(save_mean.DataPtr()),
              static_cast<float *>(save_invstd.DataPtr()), partial_ptr, n, c,
              hw_vec, hw_vec_log2, m, num_splits, update_running_stats,
              momentum, eps);
    } else {
      BatchNorm2dForwardStatsKernel<kReduceBlockSize, T, TStat>
          <<<grid, kReduceBlockSize, 0, stream>>>(
              static_cast<const T *>(input.DataPtr()), rm_ptr, rv_ptr, nbt_ptr,
              static_cast<float *>(save_mean.DataPtr()),
              static_cast<float *>(save_invstd.DataPtr()), partial_ptr, n, c,
              hw, hw_log2, num_splits, update_running_stats, momentum, eps);
    }
  } else {
    BatchNorm2dForwardStatsKernel<kReduceBlockSize, T, TStat>
        <<<grid, kReduceBlockSize, 0, stream>>>(
            static_cast<const T *>(input.DataPtr()), rm_ptr, rv_ptr, nbt_ptr,
            static_cast<float *>(save_mean.DataPtr()),
            static_cast<float *>(save_invstd.DataPtr()), partial_ptr, n, c, hw,
            hw_log2, num_splits, update_running_stats, momentum, eps);
  }
  if (num_splits > 1) {
    BatchNorm2dForwardStatsMergeKernel<TStat>
        <<<static_cast<unsigned int>(c), kMaxSplits, 0, stream>>>(
            partial_ptr, rm_ptr, rv_ptr, nbt_ptr,
            static_cast<float *>(save_mean.DataPtr()),
            static_cast<float *>(save_invstd.DataPtr()), m, num_splits,
            update_running_stats, momentum, eps);
  }
}

template <typename T, typename TParam, int kAct>
void LaunchBackwardReduceAct(const Tensor &grad_output, const Tensor &input,
                             const std::shared_ptr<Tensor> &weight,
                             const std::shared_ptr<Tensor> &bias,
                             const Tensor &save_mean, const Tensor &save_invstd,
                             const std::shared_ptr<Tensor> &grad_weight,
                             const std::shared_ptr<Tensor> &grad_bias,
                             Tensor &sum_dy_buf, Tensor &sum_dy_xhat_buf,
                             DoublePair *partial_ptr, int64_t n, int64_t c,
                             int64_t hw, int hw_log2, int num_splits,
                             cudaStream_t stream) {
  const auto *w_ptr = weight != nullptr
                          ? static_cast<const TParam *>(weight->DataPtr())
                          : nullptr;
  const auto *b_ptr =
      bias != nullptr ? static_cast<const TParam *>(bias->DataPtr()) : nullptr;
  auto *gw_ptr = grad_weight != nullptr
                     ? static_cast<TParam *>(grad_weight->DataPtr())
                     : nullptr;
  auto *gb_ptr = grad_bias != nullptr
                     ? static_cast<TParam *>(grad_bias->DataPtr())
                     : nullptr;
  const dim3 grid(static_cast<unsigned int>(c),
                  static_cast<unsigned int>(num_splits));

  constexpr int kVec = static_cast<int>(16 / sizeof(T));
  constexpr int kShift = VecShift<T>();
  if constexpr (kVec >= 4) {
    if ((hw % kVec) == 0 && IsAligned16(grad_output.DataPtr()) &&
        IsAligned16(input.DataPtr())) {
      const int64_t hw_vec = hw / kVec;
      const int hw_vec_log2 = hw_log2 >= kShift ? (hw_log2 - kShift) : -1;
      BatchNorm2dBackwardReduceVecKernel<kReduceBlockSize, T, TParam, kVec,
                                         kAct>
          <<<grid, kReduceBlockSize, 0, stream>>>(
              static_cast<const VecPack<T, kVec> *>(grad_output.DataPtr()),
              static_cast<const VecPack<T, kVec> *>(input.DataPtr()), w_ptr,
              b_ptr, static_cast<const float *>(save_mean.DataPtr()),
              static_cast<const float *>(save_invstd.DataPtr()), gw_ptr, gb_ptr,
              static_cast<float *>(sum_dy_buf.DataPtr()),
              static_cast<float *>(sum_dy_xhat_buf.DataPtr()), partial_ptr, n,
              c, hw_vec, hw_vec_log2, num_splits);
    } else {
      BatchNorm2dBackwardReduceKernel<kReduceBlockSize, T, TParam, kAct>
          <<<grid, kReduceBlockSize, 0, stream>>>(
              static_cast<const T *>(grad_output.DataPtr()),
              static_cast<const T *>(input.DataPtr()), w_ptr, b_ptr,
              static_cast<const float *>(save_mean.DataPtr()),
              static_cast<const float *>(save_invstd.DataPtr()), gw_ptr, gb_ptr,
              static_cast<float *>(sum_dy_buf.DataPtr()),
              static_cast<float *>(sum_dy_xhat_buf.DataPtr()), partial_ptr, n,
              c, hw, hw_log2, num_splits);
    }
  } else {
    BatchNorm2dBackwardReduceKernel<kReduceBlockSize, T, TParam, kAct>
        <<<grid, kReduceBlockSize, 0, stream>>>(
            static_cast<const T *>(grad_output.DataPtr()),
            static_cast<const T *>(input.DataPtr()), w_ptr, b_ptr,
            static_cast<const float *>(save_mean.DataPtr()),
            static_cast<const float *>(save_invstd.DataPtr()), gw_ptr, gb_ptr,
            static_cast<float *>(sum_dy_buf.DataPtr()),
            static_cast<float *>(sum_dy_xhat_buf.DataPtr()), partial_ptr, n, c,
            hw, hw_log2, num_splits);
  }
  if (num_splits > 1) {
    BatchNorm2dBackwardReduceMergeKernel<TParam>
        <<<static_cast<unsigned int>(c), kMaxSplits, 0, stream>>>(
            partial_ptr, static_cast<const float *>(save_invstd.DataPtr()),
            gw_ptr, gb_ptr, static_cast<float *>(sum_dy_buf.DataPtr()),
            static_cast<float *>(sum_dy_xhat_buf.DataPtr()), num_splits);
  }
}

template <typename T, typename TParam>
void LaunchBackwardReduce(const Tensor &grad_output, const Tensor &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias,
                          const Tensor &save_mean, const Tensor &save_invstd,
                          const std::shared_ptr<Tensor> &grad_weight,
                          const std::shared_ptr<Tensor> &grad_bias,
                          Tensor &sum_dy_buf, Tensor &sum_dy_xhat_buf,
                          DoublePair *partial_ptr, int64_t n, int64_t c,
                          int64_t hw, int hw_log2, int num_splits,
                          int activation, cudaStream_t stream) {
  if (activation == 1) {
    LaunchBackwardReduceAct<T, TParam, 1>(
        grad_output, input, weight, bias, save_mean, save_invstd, grad_weight,
        grad_bias, sum_dy_buf, sum_dy_xhat_buf, partial_ptr, n, c, hw, hw_log2,
        num_splits, stream);
  } else if (activation == 2) {
    LaunchBackwardReduceAct<T, TParam, 2>(
        grad_output, input, weight, bias, save_mean, save_invstd, grad_weight,
        grad_bias, sum_dy_buf, sum_dy_xhat_buf, partial_ptr, n, c, hw, hw_log2,
        num_splits, stream);
  } else {
    LaunchBackwardReduceAct<T, TParam, 0>(
        grad_output, input, weight, bias, save_mean, save_invstd, grad_weight,
        grad_bias, sum_dy_buf, sum_dy_xhat_buf, partial_ptr, n, c, hw, hw_log2,
        num_splits, stream);
  }
}

template <typename T, typename TParam, int kAct>
void LaunchForwardApplyAct(const Tensor &input,
                           const std::shared_ptr<Tensor> &weight,
                           const std::shared_ptr<Tensor> &bias,
                           const Tensor &save_mean, const Tensor &save_invstd,
                           Tensor &output, int64_t total, int64_t c, int64_t hw,
                           int hw_log2, int c_log2, cudaStream_t stream) {
  const auto *w_ptr = weight != nullptr
                          ? static_cast<const TParam *>(weight->DataPtr())
                          : nullptr;
  const auto *b_ptr =
      bias != nullptr ? static_cast<const TParam *>(bias->DataPtr()) : nullptr;

  constexpr int kVec = static_cast<int>(16 / sizeof(T));
  constexpr int kShift = VecShift<T>();
  if constexpr (kVec >= 4) {
    if ((hw % kVec) == 0 && IsAligned16(input.DataPtr()) &&
        IsAligned16(output.DataPtr())) {
      const int64_t hw_vec = hw / kVec;
      const int64_t total_vec = total / kVec;
      const int hw_vec_log2 = hw_log2 >= kShift ? (hw_log2 - kShift) : -1;
      const int blocks =
          static_cast<int>((total_vec + kApplyBlockSize - 1) / kApplyBlockSize);
      BatchNorm2dForwardApplyVecKernel<T, TParam, kVec, kAct>
          <<<blocks, kApplyBlockSize, 0, stream>>>(
              static_cast<const VecPack<T, kVec> *>(input.DataPtr()), w_ptr,
              b_ptr, static_cast<const float *>(save_mean.DataPtr()),
              static_cast<const float *>(save_invstd.DataPtr()),
              static_cast<VecPack<T, kVec> *>(output.DataPtr()), total_vec, c,
              hw_vec, hw_vec_log2, c_log2);
      return;
    }
  }

  const int blocks =
      static_cast<int>((total + kApplyBlockSize - 1) / kApplyBlockSize);
  BatchNorm2dForwardApplyKernel<T, TParam, kAct>
      <<<blocks, kApplyBlockSize, 0, stream>>>(
          static_cast<const T *>(input.DataPtr()), w_ptr, b_ptr,
          static_cast<const float *>(save_mean.DataPtr()),
          static_cast<const float *>(save_invstd.DataPtr()),
          static_cast<T *>(output.DataPtr()), total, c, hw, hw_log2, c_log2);
}

template <typename T, typename TParam>
void LaunchForwardApply(const Tensor &input,
                        const std::shared_ptr<Tensor> &weight,
                        const std::shared_ptr<Tensor> &bias,
                        const Tensor &save_mean, const Tensor &save_invstd,
                        Tensor &output, int64_t total, int64_t c, int64_t hw,
                        int hw_log2, int c_log2, int activation,
                        cudaStream_t stream) {
  if (activation == 1) {
    LaunchForwardApplyAct<T, TParam, 1>(input, weight, bias, save_mean,
                                        save_invstd, output, total, c, hw,
                                        hw_log2, c_log2, stream);
  } else if (activation == 2) {
    LaunchForwardApplyAct<T, TParam, 2>(input, weight, bias, save_mean,
                                        save_invstd, output, total, c, hw,
                                        hw_log2, c_log2, stream);
  } else {
    LaunchForwardApplyAct<T, TParam, 0>(input, weight, bias, save_mean,
                                        save_invstd, output, total, c, hw,
                                        hw_log2, c_log2, stream);
  }
}

template <typename T, typename TParam, int kAct>
void LaunchBackwardApplyAct(const Tensor &grad_output, const Tensor &input,
                            const std::shared_ptr<Tensor> &weight,
                            const std::shared_ptr<Tensor> &bias,
                            const Tensor &save_mean, const Tensor &save_invstd,
                            const Tensor &sum_dy, const Tensor &sum_dy_xhat,
                            Tensor &grad_input, int64_t total, int64_t c,
                            int64_t hw, int hw_log2, int c_log2, float inv_m,
                            bool use_batch_stats, cudaStream_t stream) {
  const auto *w_ptr = weight != nullptr
                          ? static_cast<const TParam *>(weight->DataPtr())
                          : nullptr;
  const auto *b_ptr =
      bias != nullptr ? static_cast<const TParam *>(bias->DataPtr()) : nullptr;

  constexpr int kVec = static_cast<int>(16 / sizeof(T));
  constexpr int kShift = VecShift<T>();
  if constexpr (kVec >= 4) {
    if ((hw % kVec) == 0 && IsAligned16(grad_output.DataPtr()) &&
        IsAligned16(input.DataPtr()) && IsAligned16(grad_input.DataPtr())) {
      const int64_t hw_vec = hw / kVec;
      const int64_t total_vec = total / kVec;
      const int hw_vec_log2 = hw_log2 >= kShift ? (hw_log2 - kShift) : -1;
      const int blocks =
          static_cast<int>((total_vec + kApplyBlockSize - 1) / kApplyBlockSize);
      BatchNorm2dBackwardApplyVecKernel<T, TParam, kVec, kAct>
          <<<blocks, kApplyBlockSize, 0, stream>>>(
              static_cast<const VecPack<T, kVec> *>(grad_output.DataPtr()),
              static_cast<const VecPack<T, kVec> *>(input.DataPtr()), w_ptr,
              b_ptr, static_cast<const float *>(save_mean.DataPtr()),
              static_cast<const float *>(save_invstd.DataPtr()),
              static_cast<const float *>(sum_dy.DataPtr()),
              static_cast<const float *>(sum_dy_xhat.DataPtr()),
              static_cast<VecPack<T, kVec> *>(grad_input.DataPtr()), total_vec,
              c, hw_vec, hw_vec_log2, c_log2, inv_m, use_batch_stats);
      return;
    }
  }

  const int blocks =
      static_cast<int>((total + kApplyBlockSize - 1) / kApplyBlockSize);
  BatchNorm2dBackwardApplyKernel<T, TParam, kAct>
      <<<blocks, kApplyBlockSize, 0, stream>>>(
          static_cast<const T *>(grad_output.DataPtr()),
          static_cast<const T *>(input.DataPtr()), w_ptr, b_ptr,
          static_cast<const float *>(save_mean.DataPtr()),
          static_cast<const float *>(save_invstd.DataPtr()),
          static_cast<const float *>(sum_dy.DataPtr()),
          static_cast<const float *>(sum_dy_xhat.DataPtr()),
          static_cast<T *>(grad_input.DataPtr()), total, c, hw, hw_log2, c_log2,
          inv_m, use_batch_stats);
}

template <typename T, typename TParam>
void LaunchBackwardApply(const Tensor &grad_output, const Tensor &input,
                         const std::shared_ptr<Tensor> &weight,
                         const std::shared_ptr<Tensor> &bias,
                         const Tensor &save_mean, const Tensor &save_invstd,
                         const Tensor &sum_dy, const Tensor &sum_dy_xhat,
                         Tensor &grad_input, int64_t total, int64_t c,
                         int64_t hw, int hw_log2, int c_log2, float inv_m,
                         bool use_batch_stats, int activation,
                         cudaStream_t stream) {
  if (activation == 1) {
    LaunchBackwardApplyAct<T, TParam, 1>(
        grad_output, input, weight, bias, save_mean, save_invstd, sum_dy,
        sum_dy_xhat, grad_input, total, c, hw, hw_log2, c_log2, inv_m,
        use_batch_stats, stream);
  } else if (activation == 2) {
    LaunchBackwardApplyAct<T, TParam, 2>(
        grad_output, input, weight, bias, save_mean, save_invstd, sum_dy,
        sum_dy_xhat, grad_input, total, c, hw, hw_log2, c_log2, inv_m,
        use_batch_stats, stream);
  } else {
    LaunchBackwardApplyAct<T, TParam, 0>(
        grad_output, input, weight, bias, save_mean, save_invstd, sum_dy,
        sum_dy_xhat, grad_input, total, c, hw, hw_log2, c_log2, inv_m,
        use_batch_stats, stream);
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var,
                      const std::shared_ptr<Tensor> &num_batches_tracked,
                      bool use_batch_stats, bool update_running_stats,
                      float momentum, double epsilon, int activation) {
  const float eps = static_cast<float>(epsilon);
  const auto in_shape = nn::vision::ValidateNCHWInput(input, "BatchNorm2d");
  const int64_t n = in_shape.n;
  const int64_t c = in_shape.c;
  const int64_t hw = in_shape.h * in_shape.w;
  const int64_t m = n * hw;
  const int64_t total = m * c;

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();

  // Support both FP32 master affine params (AMP) and matching-dtype params.
  bool params_are_fp32 = true;
  if (weight != nullptr) {
    CHECK_EQ(weight->Dims().size(), 1U);
    CHECK_EQ(weight->Dims()[0], c);
    params_are_fp32 = weight->Dtype() == DataType::kFLOAT32;
    if (!params_are_fp32) {
      CHECK_EQ(static_cast<int>(weight->Dtype()), static_cast<int>(dtype))
          << "BatchNorm2d weight dtype must be FP32 or match input dtype";
    }
  }
  if (bias != nullptr) {
    CHECK_EQ(bias->Dims().size(), 1U);
    CHECK_EQ(bias->Dims()[0], c);
    if (weight != nullptr) {
      CHECK_EQ(static_cast<int>(bias->Dtype()),
               static_cast<int>(weight->Dtype()))
          << "BatchNorm2d weight and bias dtype mismatch";
    } else {
      params_are_fp32 = bias->Dtype() == DataType::kFLOAT32;
      if (!params_are_fp32) {
        CHECK_EQ(static_cast<int>(bias->Dtype()), static_cast<int>(dtype))
            << "BatchNorm2d bias dtype must be FP32 or match input dtype";
      }
    }
  }

  const bool need_running_stats = !use_batch_stats || update_running_stats;
  bool stats_are_fp32 = true;
  if (need_running_stats) {
    CHECK(running_mean != nullptr && running_var != nullptr);
    CHECK_EQ(static_cast<int>(running_mean->Dtype()),
             static_cast<int>(running_var->Dtype()))
        << "BatchNorm2d running_mean and running_var dtype mismatch";
    stats_are_fp32 = running_mean->Dtype() == DataType::kFLOAT32;
    if (!stats_are_fp32) {
      CHECK_EQ(static_cast<int>(running_mean->Dtype()), static_cast<int>(dtype))
          << "BatchNorm2d running stats must be FP32 or match input dtype";
    }
  }
  if (update_running_stats && num_batches_tracked != nullptr) {
    CHECK_EQ(static_cast<int>(num_batches_tracked->Dtype()),
             static_cast<int>(DataType::kINT64));
  }

  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                              DataType::kFLOAT32, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

#ifdef USE_CUDNN_VISION
  if (nn::vision::GetCudnnVisionMode() ==
          nn::vision::CudnnVisionMode::kDeterministic &&
      use_batch_stats && update_running_stats && activation == 0 &&
      dtype == DataType::kFLOAT32 && stats_are_fp32 && weight && bias &&
      m > 1 && total <= INT32_MAX) {
    core::cuda::CudnnBatchNormForward(cuda_stream, *input, *weight, *bias,
                                      *output, *running_mean, *running_var,
                                      *save_mean, *save_invstd, momentum, eps);
    if (num_batches_tracked) {
      IncrementBatchCount<<<1, 1, 0, cuda_stream>>>(
          static_cast<int64_t *>(num_batches_tracked->DataPtr()));
      CUDA_CHECK(cudaGetLastError());
    }
    return {output, save_mean, save_invstd};
  }
#endif
  const int hw_log2 = Log2IfPowerOfTwo(hw);
  const int c_log2 = Log2IfPowerOfTwo(c);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        if (use_batch_stats) {
          const int num_splits = ChooseNumSplits(c, m);
          std::shared_ptr<Tensor> partial_buf = nullptr;
          WelfordData *partial_ptr = nullptr;
          if (num_splits > 1) {
            // Allocate stream-ordered scratch sized for c * num_splits
            // WelfordData structs (3 doubles each = 24 bytes).
            partial_buf = std::make_shared<Tensor>(
                std::vector<int64_t>{
                    c * num_splits *
                    static_cast<int64_t>(sizeof(WelfordData) / sizeof(float))},
                DataType::kFLOAT32, device);
            partial_ptr = static_cast<WelfordData *>(partial_buf->DataPtr());
          }
          if (stats_are_fp32) {
            LaunchForwardStats<T, float>(
                *input, running_mean, running_var, num_batches_tracked,
                *save_mean, *save_invstd, partial_ptr, n, c, hw, hw_log2, m,
                num_splits, update_running_stats, momentum, eps, cuda_stream);
          } else {
            LaunchForwardStats<T, T>(
                *input, running_mean, running_var, num_batches_tracked,
                *save_mean, *save_invstd, partial_ptr, n, c, hw, hw_log2, m,
                num_splits, update_running_stats, momentum, eps, cuda_stream);
          }
        } else {
          const int eval_blocks =
              static_cast<int>((c + kApplyBlockSize - 1) / kApplyBlockSize);
          if (stats_are_fp32) {
            BatchNorm2dEvalStatsKernel<float>
                <<<eval_blocks, kApplyBlockSize, 0, cuda_stream>>>(
                    static_cast<const float *>(running_mean->DataPtr()),
                    static_cast<const float *>(running_var->DataPtr()),
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()), c, eps);
          } else {
            BatchNorm2dEvalStatsKernel<T>
                <<<eval_blocks, kApplyBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(running_mean->DataPtr()),
                    static_cast<const T *>(running_var->DataPtr()),
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()), c, eps);
          }
        }

        if (params_are_fp32) {
          LaunchForwardApply<T, float>(
              *input, weight, bias, *save_mean, *save_invstd, *output, total, c,
              hw, hw_log2, c_log2, activation, cuda_stream);
        } else {
          LaunchForwardApply<T, T>(*input, weight, bias, *save_mean,
                                   *save_invstd, *output, total, c, hw, hw_log2,
                                   c_log2, activation, cuda_stream);
        }
      },
      "CUDA BatchNorm2dForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool use_batch_stats, bool update_running_stats,
                   float momentum, double eps) {
  return BatchNorm2dActForward(input, weight, bias, running_mean, running_var,
                               num_batches_tracked, use_batch_stats,
                               update_running_stats, momentum, eps,
                               /*activation=*/0);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActBackward(const std::shared_ptr<Tensor> &grad_output,
                       const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &save_mean,
                       const std::shared_ptr<Tensor> &save_invstd,
                       bool use_batch_stats, int activation) {
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input, "BatchNorm2dBackward");
  CHECK(grad_output->Dims() == input->Dims())
      << "BatchNorm2dBackward: grad_output and input shapes must match";

  const int64_t n = in_shape.n;
  const int64_t c = in_shape.c;
  const int64_t hw = in_shape.h * in_shape.w;
  const int64_t m = n * hw;
  const int64_t total = m * c;

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  bool params_are_fp32 = true;
  DataType param_dtype = DataType::kFLOAT32;
  if (weight != nullptr) {
    param_dtype = weight->Dtype();
    params_are_fp32 = param_dtype == DataType::kFLOAT32;
    if (!params_are_fp32) {
      CHECK_EQ(static_cast<int>(param_dtype), static_cast<int>(dtype))
          << "BatchNorm2dBackward weight dtype must be FP32 or match input "
             "dtype";
    }
  }

  auto grad_out_cast = grad_output->Dtype() == dtype
                           ? grad_output
                           : std::make_shared<Tensor>(grad_output->To(dtype));

  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);
  std::shared_ptr<Tensor> grad_weight =
      weight != nullptr
          ? std::make_shared<Tensor>(weight->Dims(), param_dtype, device)
          : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      weight != nullptr ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                   param_dtype, device)
                        : nullptr;

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const int hw_log2 = Log2IfPowerOfTwo(hw);
  const int c_log2 = Log2IfPowerOfTwo(c);
  const float inv_m = 1.0f / static_cast<float>(m);

  // Reduction scratch buffers in FP32 for apply phase.
  auto sum_dy_buf = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                             DataType::kFLOAT32, device);
  auto sum_dy_xhat_buf = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                  DataType::kFLOAT32, device);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        const int num_splits = ChooseNumSplits(c, m);
        std::shared_ptr<Tensor> partial_buf = nullptr;
        DoublePair *partial_ptr = nullptr;
        if (num_splits > 1) {
          partial_buf = std::make_shared<Tensor>(
              std::vector<int64_t>{
                  c * num_splits *
                  static_cast<int64_t>(sizeof(DoublePair) / sizeof(float))},
              DataType::kFLOAT32, device);
          partial_ptr = static_cast<DoublePair *>(partial_buf->DataPtr());
        }
        if (params_are_fp32) {
          LaunchBackwardReduce<T, float>(
              *grad_out_cast, *input, weight, bias, *save_mean, *save_invstd,
              grad_weight, grad_bias, *sum_dy_buf, *sum_dy_xhat_buf,
              partial_ptr, n, c, hw, hw_log2, num_splits, activation,
              cuda_stream);
          LaunchBackwardApply<T, float>(
              *grad_out_cast, *input, weight, bias, *save_mean, *save_invstd,
              *sum_dy_buf, *sum_dy_xhat_buf, *grad_input, total, c, hw, hw_log2,
              c_log2, inv_m, use_batch_stats, activation, cuda_stream);
        } else {
          LaunchBackwardReduce<T, T>(*grad_out_cast, *input, weight, bias,
                                     *save_mean, *save_invstd, grad_weight,
                                     grad_bias, *sum_dy_buf, *sum_dy_xhat_buf,
                                     partial_ptr, n, c, hw, hw_log2, num_splits,
                                     activation, cuda_stream);
          LaunchBackwardApply<T, T>(
              *grad_out_cast, *input, weight, bias, *save_mean, *save_invstd,
              *sum_dy_buf, *sum_dy_xhat_buf, *grad_input, total, c, hw, hw_log2,
              c_log2, inv_m, use_batch_stats, activation, cuda_stream);
        }
      },
      "CUDA BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    bool use_batch_stats) {
  return BatchNorm2dActBackward(grad_output, input, weight, /*bias=*/nullptr,
                                save_mean, save_invstd, use_batch_stats,
                                /*activation=*/0);
}

#ifdef USE_CUDNN_VISION
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
CudnnBatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                         const std::shared_ptr<Tensor> &input,
                         const std::shared_ptr<Tensor> &weight,
                         const std::shared_ptr<Tensor> &mean,
                         const std::shared_ptr<Tensor> &invstd, float eps) {
  CHECK(grad_output->Dims() == input->Dims());
  const auto device = input->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  auto dy = grad_output->Dtype() == DataType::kFLOAT32
                ? grad_output
                : std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  auto dw =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  auto db =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  core::cuda::CudnnBatchNormBackward(stream, *input, *weight, *mean, *invstd,
                                     *dy, *dx, *dw, *db, eps);
  return {dx, dw, db};
}
#endif

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dActForward)
REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dActBackward)
#ifdef USE_CUDNN_VISION
REGISTER_CUDA_BATCHNORM2D_KERNEL(CudnnBatchNorm2dBackward)
#endif

#undef REGISTER_CUDA_BATCHNORM2D_KERNEL
