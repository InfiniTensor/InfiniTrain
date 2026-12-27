// BatchNorm2d CUDA kernels.
//
// Algorithm reference: TensorPlay
// p10/src/backend/cuda/norm/BatchNormNativeKernels.cuh
//   - per-channel Welford statistics with warp + block merge
//   - two-value (Float2) backward reduction into (sum dY, sum dY*x_hat)
//   - separate backward elementwise stage
//   - running-stat fold with the n/(n-1) Bessel correction
//
// Layout / shape specializations:
//   NCHW, small S = N*H*W  : single-warp-per-channel variant (no block merge)
//   NCHW, general S       : 2D block Welford + split-K when S is large
//   NHWC (channels-last)  : one thread owns one channel, coalesced reduction
//
// Every tensor in InfiniTrain is contiguous; the layout is inferred from the
// shape and the channel count carried by the running-stat buffers.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace batchnorm {
#ifdef USE_CUDNN
#define CUDNN_CHECK(call)                                                    \
  do {                                                                       \
    cudnnStatus_t status_ = (call);                                          \
    CHECK_EQ(status_, CUDNN_STATUS_SUCCESS) << cudnnGetErrorString(status_); \
  } while (0)

cudnnHandle_t &GetCudnnHandle(int device_index) {
  static std::mutex map_mutex;
  static std::unordered_map<int, cudnnHandle_t> handles;
  CHECK_GE(device_index, 0);
  std::lock_guard<std::mutex> lock(map_mutex);
  auto &handle = handles[device_index];
  if (handle == nullptr) {
    CUDNN_CHECK(cudnnCreate(&handle));
  }
  return handle;
}

std::mutex &CudnnHandleMutex(int device_index) {
  static std::mutex map_mutex;
  static std::unordered_map<int, std::unique_ptr<std::mutex>> mutexes;
  CHECK_GE(device_index, 0);
  std::lock_guard<std::mutex> lock(map_mutex);
  auto &entry = mutexes[device_index];
  if (!entry) {
    entry = std::make_unique<std::mutex>();
  }
  return *entry;
}
#endif
constexpr int kWarpSize = 32;
constexpr int kBlockSize = 256;   // 8 warps
constexpr int kSmallSMax = 256;   // single-warp-per-channel threshold
constexpr int kSplitSMin = 8192;  // start splitting reduction over blocks
constexpr int kMaxSplits = 32;    // cap partial-stats buffer size

__device__ __forceinline__ float warp_shfl_xor(float v, int offset) {
  return __shfl_xor_sync(0xffffffffu, v, offset);
}

__device__ __forceinline__ int warp_shfl_xor(int v, int offset) {
  return __shfl_xor_sync(0xffffffffu, v, offset);
}

__device__ __forceinline__ int msb(int v) { return 31 - __clz(v); }

__host__ __device__ __forceinline__ int64_t ceil_div(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// Merge two (count, mean, m2) Welford accumulators. Ported verbatim from the
// reference implementation's warp/block merge recurrence.
__device__ __forceinline__ void welford_merge(float &avg_a, float &var_a,
                                              int &n_a, float avg_b,
                                              float var_b, int n_b) {
  const float factor = 1.0f / fmaxf(1.0f, static_cast<float>(n_a + n_b));
  var_a += var_b + (avg_a - avg_b) * (avg_a - avg_b) * static_cast<float>(n_a) *
                       static_cast<float>(n_b) * factor;
  avg_a = (static_cast<float>(n_a) * avg_a + static_cast<float>(n_b) * avg_b) *
          factor;
  n_a += n_b;
}

__device__ __forceinline__ void welford_warp_merge(float &avg, float &var_n,
                                                   int &n) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const float o_avg = warp_shfl_xor(avg, 1 << i);
    const int o_n = warp_shfl_xor(n, 1 << i);
    const float o_var = warp_shfl_xor(var_n, 1 << i);
    welford_merge(avg, var_n, n, o_avg, o_var, o_n);
  }
}

// Accumulate one element into a thread-local Welford accumulator.
__device__ __forceinline__ void welford_add(float &avg, float &var_n, int &n,
                                            float v) {
  const float d1 = v - avg;
  ++n;
  avg += d1 / static_cast<float>(n);
  var_n += d1 * (v - avg);
}

// ---------------------------------------------------------------------------
// NCHW layout: [N, C, H, W], reduction over N*H*W per channel.
// ---------------------------------------------------------------------------

// Partial stats: one (count, mean, m2) triple per (channel, split).
// 2D block layout (32 spatial lanes x 8 batch warps) avoids 64-bit division
// in the inner loop, matching the reference implementation's batch/feature
// loops. The split axis partitions the batch dimension.
template <typename T>
__global__ void BnNchwCollectStats(const T *__restrict__ input,
                                   float *__restrict__ partial, int64_t n_total,
                                   int64_t c_total, int64_t hw, int64_t splits,
                                   float eps) {
  const int64_t c = blockIdx.x;
  const int64_t split = blockIdx.y;
  const int lane = threadIdx.x;  // spatial lane
  const int warp = threadIdx.y;  // batch warp

  // Thread-local sum/sqsum avoids a division per element; the per-thread
  // result is converted into a Welford triple and merged across threads.
  float local_sum = 0.0f;
  float local_sqsum = 0.0f;
  int n = 0;
  for (int64_t batch = split * blockDim.y + warp; batch < n_total;
       batch += splits * blockDim.y) {
    const T *x_c = input + batch * c_total * hw + c * hw;
    for (int64_t s = lane; s < hw; s += blockDim.x) {
      const float v = common::cuda::Cast<float>(x_c[s]);
      local_sum += v;
      local_sqsum += v * v;
      ++n;
    }
  }
  float avg = n > 0 ? local_sum / static_cast<float>(n) : 0.0f;
  float var_n = n > 0 ? fmaxf(local_sqsum - local_sum * avg, 0.0f) : 0.0f;

  // Warp merge across spatial lanes, then cross-warp merge across batch warps.
  welford_warp_merge(avg, var_n, n);
  __shared__ int sh_n[kWarpSize];
  __shared__ float sh_avg[kWarpSize];
  __shared__ float sh_var[kWarpSize];
  if (lane == 0) {
    sh_n[warp] = n;
    sh_avg[warp] = avg;
    sh_var[warp] = var_n;
  }
  __syncthreads();
  if (warp == 0) {
    n = lane < blockDim.y ? sh_n[lane] : 0;
    avg = lane < blockDim.y ? sh_avg[lane] : 0.0f;
    var_n = lane < blockDim.y ? sh_var[lane] : 0.0f;
    welford_warp_merge(avg, var_n, n);
    if (lane == 0) {
      const int64_t base = c * splits + split;
      partial[3 * base + 0] = static_cast<float>(n);
      partial[3 * base + 1] = avg;
      partial[3 * base + 2] = var_n;
    }
  }
}

// Fold partials into per-channel (mean, rstd), update running stats.
__global__ void BnFoldStats(const float *__restrict__ partial,
                            float *__restrict__ running_mean,
                            float *__restrict__ running_var,
                            float *__restrict__ save_mean,
                            float *__restrict__ save_rstd, int64_t c_total,
                            int64_t splits, float momentum, float eps) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  float avg = 0.0f;
  float var_n = 0.0f;
  int n = 0;
  for (int64_t j = 0; j < splits; ++j) {
    const int64_t base = c * splits + j;
    welford_merge(avg, var_n, n, partial[3 * base + 1], partial[3 * base + 2],
                  static_cast<int>(partial[3 * base + 0]));
  }
  const float var = var_n / static_cast<float>(n);
  const float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);
  save_mean[c] = avg;
  save_rstd[c] = rstd;

  const float bessel =
      n > 1 ? static_cast<float>(n) / static_cast<float>(n - 1) : 1.0f;
  running_mean[c] = momentum * avg + (1.0f - momentum) * running_mean[c];
  running_var[c] = momentum * var * bessel + (1.0f - momentum) * running_var[c];
}

// y = gamma * (x - mean) * rstd + beta (flat, coalesced).
template <typename T>
__global__ void BnNchwTransform(const T *__restrict__ input,
                                const T *__restrict__ weight,
                                const T *__restrict__ bias,
                                const float *__restrict__ mean,
                                const float *__restrict__ rstd,
                                T *__restrict__ output, int64_t total,
                                int64_t c_total, int64_t hw) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % c_total;
  const float m = mean[c];
  const float r = rstd[c];
  const float gamma = common::cuda::Cast<float>(weight[c]);
  const float beta = common::cuda::Cast<float>(bias[c]);
  const float norm = (common::cuda::Cast<float>(input[idx]) - m) * r;
  output[idx] = common::cuda::Cast<T>(norm * gamma + beta);
}

// Eval-mode transform: mean/rstd come from running statistics.
template <typename T>
__global__ void BnNchwEvalTransform(const T *__restrict__ input,
                                    const T *__restrict__ weight,
                                    const T *__restrict__ bias,
                                    const float *__restrict__ running_mean,
                                    const float *__restrict__ running_var,
                                    T *__restrict__ output, int64_t total,
                                    int64_t c_total, int64_t hw, float eps) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % c_total;
  const float m = running_mean[c];
  const float r = rsqrtf(fmaxf(running_var[c], 0.0f) + eps);
  const float gamma = common::cuda::Cast<float>(weight[c]);
  const float beta = common::cuda::Cast<float>(bias[c]);
  const float norm = (common::cuda::Cast<float>(input[idx]) - m) * r;
  output[idx] = common::cuda::Cast<T>(norm * gamma + beta);
}

// ---------------------------------------------------------------------------
// NHWC (channels-last) layout: [N, H, W, C], reduction over N*H*W.
// Each thread owns one channel and walks the reduction axis, so accesses are
// coalesced across consecutive channels.
// ---------------------------------------------------------------------------

// Each thread owns one channel; the reduction axis is split over blocks so
// small channel counts still fill the GPU. Partial Welford triples are folded
// by BnFoldStats (shared with the NCHW path).
template <typename T>
__global__ void BnNhwcCollectStatsPartial(
    const T *__restrict__ input, float *__restrict__ partial,
    const float *__restrict__ running_mean,
    const float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_rstd, int64_t c_total, int64_t spatial_total,
    int64_t splits, bool training, float eps) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  if (!training) {
    if (blockIdx.y == 0) {
      save_mean[c] = running_mean[c];
      save_rstd[c] = rsqrtf(fmaxf(running_var[c], 0.0f) + eps);
    }
    return;
  }
  const int64_t chunk_size = ceil_div(spatial_total, splits);
  const int64_t begin = blockIdx.y * chunk_size;
  const int64_t end = min(spatial_total, begin + chunk_size);

  float avg = 0.0f;
  float var_n = 0.0f;
  int n = 0;
  for (int64_t s = begin; s < end; ++s) {
    welford_add(avg, var_n, n,
                common::cuda::Cast<float>(input[s * c_total + c]));
  }
  const int64_t base = c * splits + blockIdx.y;
  partial[3 * base + 0] = static_cast<float>(n);
  partial[3 * base + 1] = avg;
  partial[3 * base + 2] = var_n;
}

template <typename T>
__global__ void BnNhwcTransform(const T *__restrict__ input,
                                const T *__restrict__ weight,
                                const T *__restrict__ bias,
                                const float *__restrict__ mean,
                                const float *__restrict__ rstd,
                                T *__restrict__ output, int64_t total,
                                int64_t c_total) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = idx % c_total;
  const float norm =
      (common::cuda::Cast<float>(input[idx]) - mean[c]) * rstd[c];
  output[idx] =
      common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[c]) +
                            common::cuda::Cast<float>(bias[c]));
}

// ---------------------------------------------------------------------------
// Backward: Float2 two-value reduction (sum dY, sum dY*(X-mean)) + elementwise.
// ---------------------------------------------------------------------------

struct Float2 {
  float v1, v2;
  __device__ Float2() : v1(0.0f), v2(0.0f) {}
  __device__ Float2(float a, float b) : v1(a), v2(b) {}
  __device__ Float2 &operator+=(const Float2 &o) {
    v1 += o.v1;
    v2 += o.v2;
    return *this;
  }
  __device__ friend Float2 operator+(Float2 a, const Float2 &b) {
    a += b;
    return a;
  }
};

__device__ __forceinline__ Float2 warp_reduce_add(Float2 v) {
#pragma unroll
  for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
    v.v1 += __shfl_down_sync(0xffffffffu, v.v1, offset);
    v.v2 += __shfl_down_sync(0xffffffffu, v.v2, offset);
  }
  return v;
}

template <typename T>
__global__ void BnNchwBackwardReducePartial(const T *__restrict__ input,
                                            const T *__restrict__ grad_output,
                                            const float *__restrict__ mean,
                                            float *__restrict__ partial,
                                            int64_t n_total, int64_t c_total,
                                            int64_t hw, int64_t splits) {
  const int64_t c = blockIdx.x;
  const int split = blockIdx.y;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const float mean_c = mean[c];
  // Partition the batch axis across splits so small channel counts still fill
  // the GPU (the original one-block-per-channel launch under-occupied it).
  const int64_t per = (n_total + splits - 1) / splits;
  const int64_t b0 = split * per;
  const int64_t b1 = b0 + per < n_total ? b0 + per : n_total;
  Float2 local;
  for (int64_t batch = b0 + warp; batch < b1; batch += blockDim.y) {
    const int64_t base = batch * c_total * hw + c * hw;
    for (int64_t s = lane; s < hw; s += blockDim.x) {
      const float dy = common::cuda::Cast<float>(grad_output[base + s]);
      const float xmu = common::cuda::Cast<float>(input[base + s]) - mean_c;
      local += Float2(dy, dy * xmu);
    }
  }
  local = warp_reduce_add(local);
  __shared__ float sh_v1[kWarpSize];
  __shared__ float sh_v2[kWarpSize];
  if (lane == 0) {
    sh_v1[warp] = local.v1;
    sh_v2[warp] = local.v2;
  }
  __syncthreads();
  if (warp == 0) {
    Float2 total =
        lane < blockDim.y ? Float2(sh_v1[lane], sh_v2[lane]) : Float2();
    total = warp_reduce_add(total);
    if (lane == 0) {
      const int64_t base = c * splits + split;
      partial[base] = total.v1;
      partial[c_total * splits + base] = total.v2;
    }
  }
}

// Fold the per-split partials into sum_dy / sum_dy_xmu and the weight/bias
// grads.
template <typename T>
__global__ void BnNchwFoldBackward(const float *__restrict__ partial,
                                   float *__restrict__ sum_dy,
                                   float *__restrict__ sum_dy_xmu,
                                   T *__restrict__ grad_weight,
                                   T *__restrict__ grad_bias,
                                   const float *__restrict__ rstd,
                                   int64_t c_total, int64_t splits) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  float v1 = 0.0f;
  float v2 = 0.0f;
  for (int64_t j = 0; j < splits; ++j) {
    const int64_t base = c * splits + j;
    v1 += partial[base];
    v2 += partial[c_total * splits + base];
  }
  sum_dy[c] = v1;
  sum_dy_xmu[c] = v2;
  grad_bias[c] = common::cuda::Cast<T>(v1);
  grad_weight[c] = common::cuda::Cast<T>(v2 * rstd[c]);
}

template <typename T>
__global__ void BnNchwBackwardElemt(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const T *__restrict__ weight, const float *__restrict__ mean,
    const float *__restrict__ rstd, const float *__restrict__ sum_dy,
    const float *__restrict__ sum_dy_xmu, T *__restrict__ grad_input,
    int64_t total, int64_t c_total, int64_t hw, int64_t s_total,
    bool training) {
  // 3D grid: x = spatial tile, y = channel, z = batch. Keeping the channel on
  // blockIdx.y avoids a per-element 64-bit division.
  const int64_t s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= hw) {
    return;
  }
  const int64_t c = blockIdx.y;
  const int64_t batch = blockIdx.z;
  const int64_t idx = (batch * c_total + c) * hw + s;
  const float r = rstd[c];
  const float w = common::cuda::Cast<float>(weight[c]);
  const float dy = common::cuda::Cast<float>(grad_output[idx]);
  float dx = r * w * dy;
  if (training) {
    const float inv = 1.0f / static_cast<float>(s_total);
    const float factor_1 = r * r * sum_dy_xmu[c] * inv;
    const float xmu = common::cuda::Cast<float>(input[idx]) - mean[c];
    dx = (dy - sum_dy[c] * inv - xmu * factor_1) * (r * w);
  }
  grad_input[idx] = common::cuda::Cast<T>(dx);
}

template <typename T>
__global__ void BnNhwcBackwardReducePartial(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, float *__restrict__ partial,
    int64_t c_total, int64_t spatial_total, int64_t splits) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  const int64_t chunk_size = ceil_div(spatial_total, splits);
  const int64_t begin = blockIdx.y * chunk_size;
  const int64_t end = min(spatial_total, begin + chunk_size);
  const float mean_c = mean[c];
  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int64_t s = begin; s < end; ++s) {
    const int64_t idx = s * c_total + c;
    const float dy = common::cuda::Cast<float>(grad_output[idx]);
    const float xmu = common::cuda::Cast<float>(input[idx]) - mean_c;
    s1 += dy;
    s2 += dy * xmu;
  }
  const int64_t base = c * splits + blockIdx.y;
  partial[2 * base + 0] = s1;
  partial[2 * base + 1] = s2;
}

__global__ void BnNhwcFoldBackward(const float *__restrict__ partial,
                                   float *__restrict__ sum_dy,
                                   float *__restrict__ sum_dy_xmu,
                                   float *__restrict__ grad_weight_f,
                                   float *__restrict__ grad_bias_f,
                                   const float *__restrict__ rstd,
                                   int64_t c_total, int64_t splits) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int64_t j = 0; j < splits; ++j) {
    const int64_t base = c * splits + j;
    s1 += partial[2 * base + 0];
    s2 += partial[2 * base + 1];
  }
  sum_dy[c] = s1;
  sum_dy_xmu[c] = s2;
  grad_bias_f[c] = s1;
  grad_weight_f[c] = s2 * rstd[c];
}

template <typename T>
__global__ void BnNhwcBackwardElemt(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const T *__restrict__ weight, const float *__restrict__ mean,
    const float *__restrict__ rstd, const float *__restrict__ sum_dy,
    const float *__restrict__ sum_dy_xmu, T *__restrict__ grad_input,
    int64_t total, int64_t c_total, int64_t spatial_total, bool training) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = idx % c_total;
  const float r = rstd[c];
  const float w = common::cuda::Cast<float>(weight[c]);
  const float dy = common::cuda::Cast<float>(grad_output[idx]);
  float dx = r * w * dy;
  if (training) {
    const float inv = 1.0f / static_cast<float>(spatial_total);
    const float factor_1 = r * r * sum_dy_xmu[c] * inv;
    const float xmu = common::cuda::Cast<float>(input[idx]) - mean[c];
    dx = (dy - sum_dy[c] * inv - xmu * factor_1) * (r * w);
  }
  grad_input[idx] = common::cuda::Cast<T>(dx);
}

enum class Layout { kNCHW, kNHWC };

struct Shape {
  int64_t n, c, h, w, hw, s, total;
  Layout layout;
};

Shape InferShape(const Tensor &input, int64_t channels, int layout) {
  CHECK_EQ(input.Dims().size(), 4)
      << "BatchNorm2d expects a 4D [N, C, H, W] or [N, H, W, C] input";
  const auto &d = input.Dims();
  Shape shape{};
  if (layout == 0) {
    CHECK_EQ(d[1], channels);
    shape.layout = Layout::kNCHW;
    shape.n = d[0];
    shape.c = d[1];
    shape.h = d[2];
    shape.w = d[3];
    shape.hw = shape.h * shape.w;
  } else {
    CHECK_EQ(d[3], channels);
    shape.layout = Layout::kNHWC;
    shape.n = d[0];
    shape.c = d[3];
    shape.h = d[1];
    shape.w = d[2];
    shape.hw = shape.h * shape.w;
  }
  shape.s = shape.n * shape.hw;
  shape.total = shape.s * shape.c;
  CHECK_GT(shape.s, 0);
  CHECK_GT(shape.c, 0);
  return shape;
}

struct Plan {
  bool split;
  int64_t splits;
};

// Eval mode: saved (mean, rstd) are copies of the running statistics.
__global__ void BnCopyRunningStats(const float *__restrict__ running_mean,
                                   const float *__restrict__ running_var,
                                   float *__restrict__ mean,
                                   float *__restrict__ rstd, int64_t c_total,
                                   float eps) {
  const int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= c_total) {
    return;
  }
  mean[c] = running_mean[c];
  rstd[c] = rsqrtf(fmaxf(running_var[c], 0.0f) + eps);
}

Plan ChoosePlan(const Shape &shape) {
  Plan plan{true, 1};
  if (shape.layout == Layout::kNCHW) {
    if (shape.s >= kSplitSMin) {
      // Enough splits to fill the GPU even for small channel counts.
      plan.splits =
          std::min<int64_t>(kMaxSplits, std::max<int64_t>(1, shape.s / 4096));
    }
  } else {
    // NHWC: split the reduction axis so small channel counts still fill the
    // GPU. Each thread walks one channel, so no cross-thread merge is needed.
    plan.splits = std::min<int64_t>(256, std::max<int64_t>(1, shape.s / 512));
  }
  return plan;
}

cudaStream_t CurrentStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

#ifdef USE_CUDNN
struct BnDescKey {
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;
  bool operator==(const BnDescKey &) const = default;
};

struct BnDescKeyHash {
  size_t operator()(const BnDescKey &key) const {
    uint64_t h = static_cast<uint64_t>(key.n);
    for (int64_t v : {key.c, key.h, key.w}) {
      h = (h ^ static_cast<uint64_t>(v)) * 0x9E3779B97F4A7C15ULL;
    }
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

struct BnTensorDescs {
  cudnnTensorDescriptor_t data = nullptr;
  cudnnTensorDescriptor_t bn = nullptr;
  BnTensorDescs(int64_t n, int64_t c, int64_t h, int64_t w) {
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&data));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&bn));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        data, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(n),
        static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        bn, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, static_cast<int>(c), 1, 1));
  }
  ~BnTensorDescs() {
    if (data != nullptr) cudnnDestroyTensorDescriptor(data);
    if (bn != nullptr) cudnnDestroyTensorDescriptor(bn);
  }
  BnTensorDescs(const BnTensorDescs &) = delete;
  BnTensorDescs &operator=(const BnTensorDescs &) = delete;
};

const BnTensorDescs &GetBnTensorDescs(int64_t n, int64_t c, int64_t h,
                                      int64_t w) {
  thread_local std::unordered_map<BnDescKey, std::unique_ptr<BnTensorDescs>,
                                  BnDescKeyHash>
      cache;
  const BnDescKey key{n, c, h, w};
  auto it = cache.find(key);
  if (it == cache.end()) {
    it = cache.emplace(key, std::make_unique<BnTensorDescs>(n, c, h, w)).first;
  }
  return *it->second;
}
#endif
}  // namespace batchnorm

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias,
                 const std::shared_ptr<Tensor> &running_mean,
                 const std::shared_ptr<Tensor> &running_var,
                 const bool training, const float momentum, const double eps,
                 const int layout) {
  using namespace batchnorm;
  const auto shape = InferShape(*input, running_mean->Dims()[0], layout);
  CHECK_EQ(weight->Dims()[0], shape.c);
  CHECK_EQ(bias->Dims()[0], shape.c);
  CHECK_EQ(running_var->Dims()[0], shape.c);

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{shape.c},
                                       DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{shape.c},
                                       DataType::kFLOAT32, device);
  auto stream = CurrentStream(device);
  const auto plan = ChoosePlan(shape);
  const float eps_f = static_cast<float>(eps);

#ifdef USE_CUDNN
  if (dtype == DataType::kFLOAT32 && shape.layout == Layout::kNCHW &&
      training) {
    const BnTensorDescs &descs =
        GetBnTensorDescs(shape.n, shape.c, shape.h, shape.w);
    std::lock_guard<std::mutex> lock(CudnnHandleMutex(device.index()));
    auto &handle = GetCudnnHandle(device.index());
    CUDNN_CHECK(cudnnSetStream(handle, stream));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnBatchNormalizationForwardTrainingEx(
        handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, &alpha, &beta,
        descs.data, input->DataPtr(), nullptr, nullptr, descs.data,
        output->DataPtr(), descs.bn, weight->DataPtr(), bias->DataPtr(),
        static_cast<double>(momentum), running_mean->DataPtr(),
        running_var->DataPtr(), eps, mean->DataPtr(), rstd->DataPtr(), nullptr,
        nullptr, 0, nullptr, 0));
    return {output, mean, rstd};
  }
#endif

  if (shape.layout == Layout::kNCHW && training) {
    // Welford collect (split-K) -> fold + running stats -> affine transform.
    auto partial = std::make_shared<Tensor>(
        std::vector<int64_t>{shape.c * plan.splits * 3}, DataType::kFLOAT32,
        device);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          BnNchwCollectStats<T>
              <<<dim3(shape.c, plan.splits), dim3(kWarpSize, 8), 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<float *>(partial->DataPtr()), shape.n, shape.c,
                  shape.hw, plan.splits, eps_f);
        },
        "CUDA BatchNormNchwCollectStats");
    BnFoldStats<<<ceil_div(shape.c, kBlockSize), kBlockSize, 0, stream>>>(
        static_cast<const float *>(partial->DataPtr()),
        static_cast<float *>(running_mean->DataPtr()),
        static_cast<float *>(running_var->DataPtr()),
        static_cast<float *>(mean->DataPtr()),
        static_cast<float *>(rstd->DataPtr()), shape.c, plan.splits, momentum,
        eps_f);
  } else if (!training) {
    BnCopyRunningStats<<<ceil_div(shape.c, kBlockSize), kBlockSize, 0,
                         stream>>>(
        static_cast<const float *>(running_mean->DataPtr()),
        static_cast<const float *>(running_var->DataPtr()),
        static_cast<float *>(mean->DataPtr()),
        static_cast<float *>(rstd->DataPtr()), shape.c, eps_f);
  } else {
    // NHWC training: split Welford over the reduction axis, then fold.
    auto partial = std::make_shared<Tensor>(
        std::vector<int64_t>{shape.c * plan.splits * 3}, DataType::kFLOAT32,
        device);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          BnNhwcCollectStatsPartial<T>
              <<<dim3(ceil_div(shape.c, kBlockSize), plan.splits), kBlockSize,
                 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<float *>(partial->DataPtr()),
                  static_cast<const float *>(running_mean->DataPtr()),
                  static_cast<const float *>(running_var->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()), shape.c, shape.s,
                  plan.splits, true, eps_f);
        },
        "CUDA BatchNormNhwcCollectStats");
    BnFoldStats<<<ceil_div(shape.c, kBlockSize), kBlockSize, 0, stream>>>(
        static_cast<const float *>(partial->DataPtr()),
        static_cast<float *>(running_mean->DataPtr()),
        static_cast<float *>(running_var->DataPtr()),
        static_cast<float *>(mean->DataPtr()),
        static_cast<float *>(rstd->DataPtr()), shape.c, plan.splits, momentum,
        eps_f);
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (shape.layout == Layout::kNCHW && training) {
          BnNchwTransform<T>
              <<<ceil_div(shape.total, kBlockSize), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), shape.total, shape.c,
                  shape.hw);
        } else if (shape.layout == Layout::kNCHW) {
          BnNchwEvalTransform<T>
              <<<ceil_div(shape.total, kBlockSize), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<const float *>(running_mean->DataPtr()),
                  static_cast<const float *>(running_var->DataPtr()),
                  static_cast<T *>(output->DataPtr()), shape.total, shape.c,
                  shape.hw, eps_f);
        } else {
          BnNhwcTransform<T>
              <<<ceil_div(shape.total, kBlockSize), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), shape.total, shape.c);
        }
      },
      "CUDA BatchNormTransform");

  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output,
                  const bool training, const int layout, const double eps) {
  using namespace batchnorm;
  const auto shape = InferShape(*input, weight->Dims()[0], layout);
  const auto plan = ChoosePlan(shape);

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);
  auto grad_weight = std::make_shared<Tensor>(weight->Dims(), dtype, device);
  auto grad_bias = std::make_shared<Tensor>(weight->Dims(), dtype, device);
  auto sum_dy = std::make_shared<Tensor>(std::vector<int64_t>{shape.c},
                                         DataType::kFLOAT32, device);
  auto sum_dy_xmu = std::make_shared<Tensor>(std::vector<int64_t>{shape.c},
                                             DataType::kFLOAT32, device);
  auto stream = CurrentStream(device);

#ifdef USE_CUDNN
  if (dtype == DataType::kFLOAT32 && shape.layout == Layout::kNCHW &&
      training) {
    const BnTensorDescs &descs =
        GetBnTensorDescs(shape.n, shape.c, shape.h, shape.w);
    std::lock_guard<std::mutex> lock(CudnnHandleMutex(device.index()));
    auto &handle = GetCudnnHandle(device.index());
    CUDNN_CHECK(cudnnSetStream(handle, stream));
    const float alpha_data = 1.0f;
    const float beta_data = 0.0f;
    const float alpha_param = 1.0f;
    const float beta_param = 0.0f;
    CUDNN_CHECK(cudnnBatchNormalizationBackwardEx(
        handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, &alpha_data,
        &beta_data, &alpha_param, &beta_param, descs.data, input->DataPtr(),
        nullptr, nullptr, descs.data, grad_output->DataPtr(), nullptr, nullptr,
        descs.data, grad_input->DataPtr(), descs.bn, weight->DataPtr(), nullptr,
        grad_weight->DataPtr(), grad_bias->DataPtr(), eps, mean->DataPtr(),
        rstd->DataPtr(), nullptr, nullptr, 0, nullptr, 0));
    return {grad_input, grad_weight, grad_bias};
  }
#endif

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (shape.layout == Layout::kNCHW) {
          // Split the batch reduction across blocks so small channel counts
          // still fill the GPU, then fold the partials.
          const int64_t bw_splits =
              std::min<int64_t>(shape.n, std::max<int64_t>(1, 1024 / shape.c));
          auto partial = std::make_shared<Tensor>(
              std::vector<int64_t>{shape.c * bw_splits * 2}, DataType::kFLOAT32,
              device);
          BnNchwBackwardReducePartial<T>
              <<<dim3(static_cast<unsigned>(shape.c),
                      static_cast<unsigned>(bw_splits)),
                 dim3(kWarpSize, 8), 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<float *>(partial->DataPtr()), shape.n, shape.c,
                  shape.hw, bw_splits);
          BnNchwFoldBackward<T>
              <<<ceil_div(shape.c, kBlockSize), kBlockSize, 0, stream>>>(
                  static_cast<const float *>(partial->DataPtr()),
                  static_cast<float *>(sum_dy->DataPtr()),
                  static_cast<float *>(sum_dy_xmu->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()), shape.c,
                  bw_splits);
          BnNchwBackwardElemt<T>
              <<<dim3(static_cast<unsigned>(ceil_div(shape.hw, kBlockSize)),
                      static_cast<unsigned>(shape.c),
                      static_cast<unsigned>(shape.n)),
                 kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<const float *>(sum_dy->DataPtr()),
                  static_cast<const float *>(sum_dy_xmu->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), shape.total, shape.c,
                  shape.hw, shape.s, training);
        } else {
          CHECK(dtype == DataType::kFLOAT32)
              << "NHWC BatchNorm backward currently supports FP32 only";
          auto partial2 = std::make_shared<Tensor>(
              std::vector<int64_t>{shape.c * plan.splits * 2},
              DataType::kFLOAT32, device);
          BnNhwcBackwardReducePartial<T>
              <<<dim3(ceil_div(shape.c, kBlockSize), plan.splits), kBlockSize,
                 0, stream>>>(static_cast<const T *>(input->DataPtr()),
                              static_cast<const T *>(grad_output->DataPtr()),
                              static_cast<const float *>(mean->DataPtr()),
                              static_cast<float *>(partial2->DataPtr()),
                              shape.c, shape.s, plan.splits);
          BnNhwcFoldBackward<<<ceil_div(shape.c, kBlockSize), kBlockSize, 0,
                               stream>>>(
              static_cast<const float *>(partial2->DataPtr()),
              static_cast<float *>(sum_dy->DataPtr()),
              static_cast<float *>(sum_dy_xmu->DataPtr()),
              static_cast<float *>(grad_weight->DataPtr()),
              static_cast<float *>(grad_bias->DataPtr()),
              static_cast<const float *>(rstd->DataPtr()), shape.c,
              plan.splits);
          BnNhwcBackwardElemt<T>
              <<<ceil_div(shape.total, kBlockSize), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<const float *>(sum_dy->DataPtr()),
                  static_cast<const float *>(sum_dy_xmu->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), shape.total, shape.c,
                  shape.s, training);
        }
      },
      "CUDA BatchNormBackward");

  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNormForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNormBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
