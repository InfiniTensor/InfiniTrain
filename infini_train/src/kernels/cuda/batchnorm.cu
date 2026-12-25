#include <algorithm>
#ifdef USE_CUDNN
#include <array>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef USE_CUDNN
#include <cstring>
#include <functional>
#endif
#include <limits>
#include <memory>
#ifdef USE_CUDNN
#include <mutex>
#endif
#include <tuple>
#ifdef USE_CUDNN
#include <unordered_map>
#include <unordered_set>
#include <utility>
#endif
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#ifdef USE_CUDNN
#include "infini_train/include/autograd/conv.h"
#endif
#include "infini_train/include/common/common.h"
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

#ifdef USE_CUDNN
#include "infini_train/src/kernels/cuda/common/cudnn.cuh"
#endif

namespace infini_train::kernels::cuda {
namespace {

#ifdef USE_CUDNN
int GetCudnnBatchNormMode() {
  const char *env = std::getenv("INFINITRAIN_CUDNN_BN");
  if (env != nullptr && env[0] != '\0') {
    if (env[1] == '\0' && env[0] >= '0' && env[0] <= '3') {
      return env[0] - '0';
    }
    return 0;
  }
  const ConvBackend backend = GetConvBackend();
  if (backend == ConvBackend::kAuto || backend == ConvBackend::kCudnn) {
    return 3;
  }
  return 0;
}

enum class PersistentBnPolicy {
  kDisabled,
  kEnabled,
  kForceFallbackTest,
  kForceBackwardFallbackTest,
};

// Precedence: non-empty INFINITRAIN_CUDNN_BN_PERSISTENT takes top priority;
// non-"0" INFINITRAIN_DETERMINISTIC disables SPATIAL_PERSISTENT (matching
// conv.cu and PyTorch cudnn.deterministic=True); unset/empty defaults to
// kEnabled (matching conv.cu and PyTorch default False).
PersistentBnPolicy GetPersistentBnPolicy() {
  const char *env = std::getenv("INFINITRAIN_CUDNN_BN_PERSISTENT");
  if (env != nullptr && env[0] != '\0') {
    if (std::strcmp(env, "1") == 0) {
      return PersistentBnPolicy::kEnabled;
    }
    if (std::strcmp(env, "0") == 0) {
      return PersistentBnPolicy::kDisabled;
    }
    if (std::strcmp(env, "fallback_test") == 0) {
      return PersistentBnPolicy::kForceFallbackTest;
    }
    if (std::strcmp(env, "bwd_fallback_test") == 0) {
      return PersistentBnPolicy::kForceBackwardFallbackTest;
    }
    return PersistentBnPolicy::kEnabled;
  }
  const char *det = std::getenv("INFINITRAIN_DETERMINISTIC");
  if (det != nullptr && det[0] != '\0' && std::strcmp(det, "0") != 0) {
    return PersistentBnPolicy::kDisabled;
  }
  return PersistentBnPolicy::kEnabled;
}

cudnnDataType_t ToCudnnBnDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    default:
      LOG(FATAL) << "Unsupported cuDNN BatchNorm2d dtype: "
                 << static_cast<int>(dt);
      return CUDNN_DATA_FLOAT;
  }
}

bool SupportsCudnnBnDataType(DataType dt, Device device) {
  if (dt == DataType::kFLOAT32 || dt == DataType::kFLOAT16) {
    return true;
  }
  if (dt != DataType::kBFLOAT16) {
    return false;
  }
  constexpr int kMaxCachedGpus = 64;
  static std::mutex mu;
  static std::array<int, kMaxCachedGpus> cached_major = [] {
    std::array<int, kMaxCachedGpus> arr{};
    arr.fill(-1);
    return arr;
  }();
  const int dev_idx = device.index();
  if (dev_idx >= 0 && dev_idx < kMaxCachedGpus) {
    std::lock_guard<std::mutex> lock(mu);
    int &entry = cached_major[static_cast<size_t>(dev_idx)];
    if (entry < 0) {
      int major = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor, dev_idx));
      entry = major;
    }
    return entry >= 8;
  }
  int major = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    dev_idx));
  return major >= 8;
}

struct BatchNormDescriptors {
  BatchNormDescriptors() = default;
  BatchNormDescriptors(const BatchNormDescriptors &) = delete;
  BatchNormDescriptors &operator=(const BatchNormDescriptors &) = delete;

  cudnnStatus_t Init(const std::vector<int64_t> &dims, cudnnDataType_t data_dt,
                     cudnnBatchNormMode_t bn_mode) {
    cudnnStatus_t st = cudnnCreateTensorDescriptor(&data);
    if (st != CUDNN_STATUS_SUCCESS) {
      return st;
    }
    st = cudnnCreateTensorDescriptor(&params);
    if (st != CUDNN_STATUS_SUCCESS) {
      return st;
    }
    st = cudnnSetTensor4dDescriptor(data, CUDNN_TENSOR_NCHW, data_dt, dims[0],
                                    dims[1], dims[2], dims[3]);
    if (st != CUDNN_STATUS_SUCCESS) {
      return st;
    }
    return cudnnDeriveBNTensorDescriptor(params, data, bn_mode);
  }

  ~BatchNormDescriptors() {
    if (params != nullptr) {
      cudnnDestroyTensorDescriptor(params);
    }
    if (data != nullptr) {
      cudnnDestroyTensorDescriptor(data);
    }
  }

  cudnnTensorDescriptor_t data = nullptr;
  cudnnTensorDescriptor_t params = nullptr;
  cudnnStatus_t init_status = CUDNN_STATUS_SUCCESS;
};

struct BnDescKey {
  int data_dt = 0;
  int bn_mode = 0;
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;

  bool operator==(const BnDescKey &other) const = default;
};

struct BnDescKeyHash {
  size_t operator()(const BnDescKey &k) const noexcept {
    size_t h = std::hash<int>{}(k.data_dt);
    auto mix = [&h](int64_t v) {
      h ^=
          std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.bn_mode);
    mix(k.n);
    mix(k.c);
    mix(k.h);
    mix(k.w);
    return h;
  }
};

constexpr int kMaxCachedBnGpus = 64;
constexpr size_t kMaxCachedBnDescsPerDevice = 512;

std::pair<std::shared_ptr<BatchNormDescriptors>, cudnnStatus_t>
GetCachedBatchNormDescriptors(Device device, const std::vector<int64_t> &dims,
                              cudnnDataType_t data_dt,
                              cudnnBatchNormMode_t bn_mode) {
  struct DeviceBnDescCache {
    std::mutex mutex;
    std::unordered_map<BnDescKey, std::shared_ptr<BatchNormDescriptors>,
                       BnDescKeyHash>
        descs;
  };
  // Intentionally heap-allocated to avoid destroying descriptors after CUDA
  // driver shutdown during static destruction (matching CachedCudnnPlan).
  static auto *global_bn_caches =
      new std::array<DeviceBnDescCache, kMaxCachedBnGpus>();

  const int dev_idx = device.index();
  CHECK(dev_idx >= 0 && dev_idx < kMaxCachedBnGpus);
  auto &dev_cache = global_bn_caches->at(static_cast<size_t>(dev_idx));
  const BnDescKey key{
      .data_dt = static_cast<int>(data_dt),
      .bn_mode = static_cast<int>(bn_mode),
      .n = dims[0],
      .c = dims[1],
      .h = dims[2],
      .w = dims[3],
  };

  std::lock_guard<std::mutex> lock(dev_cache.mutex);
  auto it = dev_cache.descs.find(key);
  if (it != dev_cache.descs.end()) {
    return {it->second, it->second->init_status};
  }
  if (dev_cache.descs.size() >= kMaxCachedBnDescsPerDevice) {
    dev_cache.descs.clear();
  }
  auto desc = std::make_shared<BatchNormDescriptors>();
  desc->init_status = desc->Init(dims, data_dt, bn_mode);
  if (desc->init_status == CUDNN_STATUS_SUCCESS) {
    dev_cache.descs.emplace(key, desc);
  }
  return {desc, desc->init_status};
}

struct PersistentBnSupportKey {
  int dev_idx = 0;
  int data_dt = 0;
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;

  bool operator==(const PersistentBnSupportKey &other) const = default;
};

struct PersistentBnSupportKeyHash {
  size_t operator()(const PersistentBnSupportKey &k) const noexcept {
    size_t h = std::hash<int>{}(k.dev_idx);
    auto mix = [&h](int64_t v) {
      h ^=
          std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.data_dt);
    mix(k.n);
    mix(k.c);
    mix(k.h);
    mix(k.w);
    return h;
  }
};

constexpr size_t kMaxCachedUnsupportedPersistentBn = 512;

struct UnsupportedPersistentBnCache {
  std::mutex mutex;
  std::unordered_set<PersistentBnSupportKey, PersistentBnSupportKeyHash>
      entries;
};

UnsupportedPersistentBnCache &GetUnsupportedPersistentBnCache() {
  static auto *cache = new UnsupportedPersistentBnCache();
  return *cache;
}

bool IsKnownUnsupportedPersistentBn(const PersistentBnSupportKey &key) {
  auto &cache = GetUnsupportedPersistentBnCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  return cache.entries.find(key) != cache.entries.end();
}

void MarkUnsupportedPersistentBn(const PersistentBnSupportKey &key) {
  auto &cache = GetUnsupportedPersistentBnCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (cache.entries.size() >= kMaxCachedUnsupportedPersistentBn) {
    cache.entries.clear();
  }
  cache.entries.insert(key);
}
#endif

constexpr int kBnBlockSize = 256;
constexpr int kMaxTilesPerChannel = 32;

int ChooseBnTiles(int64_t channels, int64_t m_count) {
  if (m_count <= kBnBlockSize * 4) {
    return 1;
  }
  const int64_t by_work = CEIL_DIV(m_count, kBnBlockSize * 8);
  const int64_t by_sms =
      std::max<int64_t>(1, 1024 / std::max<int64_t>(1, channels));
  const int64_t tiles = std::min<int64_t>(
      kMaxTilesPerChannel, std::max<int64_t>(1, std::min(by_work, by_sms)));
  return static_cast<int>(tiles);
}

template <int BLOCK_SIZE, typename TIn, typename TStat>
__global__ void BatchNorm2dStatsTrainSingleBlockKernel(
    const TIn *__restrict__ in_ptr, float *__restrict__ save_mean_ptr,
    float *__restrict__ save_invstd_ptr, TStat *__restrict__ running_mean_ptr,
    TStat *__restrict__ running_var_ptr, int64_t n_batch, int64_t channels,
    int64_t hw, float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_sum;
  __shared__ typename BlockReduce::TempStorage temp_var;
  __shared__ float shared_mean;

  const int64_t c = blockIdx.x;
  if (c >= channels) {
    return;
  }
  const int64_t m_count = n_batch * hw;

  float local_sum = 0.0f;
  for (int64_t i = threadIdx.x; i < m_count; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    local_sum += common::cuda::Cast<float>(in_ptr[offset]);
  }
  const float total_sum = BlockReduce(temp_sum).Sum(local_sum);
  if (threadIdx.x == 0) {
    shared_mean = static_cast<float>(static_cast<double>(total_sum) /
                                     static_cast<double>(m_count));
  }
  __syncthreads();

  const float mean_f = shared_mean;
  float local_sq_sum = 0.0f;
  for (int64_t i = threadIdx.x; i < m_count; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    const float diff = common::cuda::Cast<float>(in_ptr[offset]) - mean_f;
    local_sq_sum += diff * diff;
  }
  const float total_sq_sum = BlockReduce(temp_var).Sum(local_sq_sum);

  if (threadIdx.x == 0) {
    const double mean_d =
        static_cast<double>(total_sum) / static_cast<double>(m_count);
    const double sq_d = static_cast<double>(total_sq_sum);
    const double var_biased_d = sq_d / static_cast<double>(m_count);
    const double invstd_d = 1.0 / sqrt(var_biased_d + static_cast<double>(eps));
    save_mean_ptr[c] = mean_f;
    save_invstd_ptr[c] = static_cast<float>(invstd_d);

    if (running_mean_ptr != nullptr && running_var_ptr != nullptr) {
      const double mom = static_cast<double>(momentum);
      const double rm_old =
          static_cast<double>(common::cuda::Cast<float>(running_mean_ptr[c]));
      const double rv_old =
          static_cast<double>(common::cuda::Cast<float>(running_var_ptr[c]));
      const double var_unbiased_d =
          (m_count > 1) ? (sq_d / static_cast<double>(m_count - 1))
                        : var_biased_d;
      running_mean_ptr[c] = common::cuda::Cast<TStat>(
          static_cast<float>((1.0 - mom) * rm_old + mom * mean_d));
      running_var_ptr[c] = common::cuda::Cast<TStat>(
          static_cast<float>((1.0 - mom) * rv_old + mom * var_unbiased_d));
    }
  }
}

template <int BLOCK_SIZE, typename TIn>
__global__ void BatchNorm2dStatsSumStage1Kernel(const TIn *__restrict__ in_ptr,
                                                float *__restrict__ partial_sum,
                                                int64_t n_batch,
                                                int64_t channels, int64_t hw,
                                                int tiles) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= channels || t >= tiles) {
    return;
  }
  const int64_t m_count = n_batch * hw;
  const int64_t items_per_tile = (m_count + tiles - 1) / tiles;
  const int64_t tile_start = static_cast<int64_t>(t) * items_per_tile;
  const int64_t tile_end = tile_start + items_per_tile < m_count
                               ? tile_start + items_per_tile
                               : m_count;

  float local_sum = 0.0f;
  for (int64_t i = tile_start + threadIdx.x; i < tile_end; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    local_sum += common::cuda::Cast<float>(in_ptr[offset]);
  }
  const float block_sum = BlockReduce(temp_storage).Sum(local_sum);
  if (threadIdx.x == 0) {
    partial_sum[c * tiles + t] = block_sum;
  }
}

__global__ void BatchNorm2dStatsMeanStage2Kernel(
    const float *__restrict__ partial_sum, double *__restrict__ mean_d_out,
    float *__restrict__ save_mean_ptr, int64_t channels, int64_t m_count,
    int tiles) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double sum_d = 0.0;
  const float *row = partial_sum + c * tiles;
  for (int t = 0; t < tiles; ++t) {
    sum_d += static_cast<double>(row[t]);
  }
  const double mean_d = sum_d / static_cast<double>(m_count);
  mean_d_out[c] = mean_d;
  save_mean_ptr[c] = static_cast<float>(mean_d);
}

template <int BLOCK_SIZE, typename TIn>
__global__ void BatchNorm2dStatsVarStage1Kernel(
    const TIn *__restrict__ in_ptr, const float *__restrict__ save_mean_ptr,
    float *__restrict__ partial_sq, int64_t n_batch, int64_t channels,
    int64_t hw, int tiles) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= channels || t >= tiles) {
    return;
  }
  const int64_t m_count = n_batch * hw;
  const int64_t items_per_tile = (m_count + tiles - 1) / tiles;
  const int64_t tile_start = static_cast<int64_t>(t) * items_per_tile;
  const int64_t tile_end = tile_start + items_per_tile < m_count
                               ? tile_start + items_per_tile
                               : m_count;
  const float mean_c = save_mean_ptr[c];

  float local_sq = 0.0f;
  for (int64_t i = tile_start + threadIdx.x; i < tile_end; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    const float diff = common::cuda::Cast<float>(in_ptr[offset]) - mean_c;
    local_sq += diff * diff;
  }
  const float block_sq = BlockReduce(temp_storage).Sum(local_sq);
  if (threadIdx.x == 0) {
    partial_sq[c * tiles + t] = block_sq;
  }
}

template <typename TStat>
__global__ void BatchNorm2dStatsVarStage2Kernel(
    const float *__restrict__ partial_sq, const double *__restrict__ mean_d_in,
    float *__restrict__ save_invstd_ptr, TStat *__restrict__ running_mean_ptr,
    TStat *__restrict__ running_var_ptr, int64_t channels, int64_t m_count,
    int tiles, float momentum, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double sq_d = 0.0;
  const float *row = partial_sq + c * tiles;
  for (int t = 0; t < tiles; ++t) {
    sq_d += static_cast<double>(row[t]);
  }
  const double var_biased_d = sq_d / static_cast<double>(m_count);
  const double invstd_d = 1.0 / sqrt(var_biased_d + static_cast<double>(eps));
  save_invstd_ptr[c] = static_cast<float>(invstd_d);

  if (running_mean_ptr != nullptr && running_var_ptr != nullptr) {
    const double mean_d = mean_d_in[c];
    const double mom = static_cast<double>(momentum);
    const double rm_old =
        static_cast<double>(common::cuda::Cast<float>(running_mean_ptr[c]));
    const double rv_old =
        static_cast<double>(common::cuda::Cast<float>(running_var_ptr[c]));
    const double var_unbiased_d =
        (m_count > 1) ? (sq_d / static_cast<double>(m_count - 1))
                      : var_biased_d;
    running_mean_ptr[c] = common::cuda::Cast<TStat>(
        static_cast<float>((1.0 - mom) * rm_old + mom * mean_d));
    running_var_ptr[c] = common::cuda::Cast<TStat>(
        static_cast<float>((1.0 - mom) * rv_old + mom * var_unbiased_d));
  }
}

template <typename TStat>
__global__ void BatchNorm2dStatsEvalKernel(const TStat *__restrict__ rm_ptr,
                                           const TStat *__restrict__ rv_ptr,
                                           float *__restrict__ save_mean_ptr,
                                           float *__restrict__ save_invstd_ptr,
                                           int64_t channels, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const float mean = common::cuda::Cast<float>(rm_ptr[c]);
  const float var = common::cuda::Cast<float>(rv_ptr[c]);
  save_mean_ptr[c] = mean;
  save_invstd_ptr[c] = rsqrtf(var + eps);
}

template <typename TData, typename TParam>
__global__ void BatchNorm2dNormalizeForwardKernel(
    const TData *__restrict__ in_ptr, const TParam *__restrict__ weight_ptr,
    const TParam *__restrict__ bias_ptr,
    const float *__restrict__ save_mean_ptr,
    const float *__restrict__ save_invstd_ptr, TData *__restrict__ out_ptr,
    int64_t total_elems, int64_t channels, int64_t hw) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems; idx += grid_stride) {
    const int64_t c = (idx / hw) % channels;
    const float mean = save_mean_ptr[c];
    const float invstd = save_invstd_ptr[c];
    const float gamma =
        weight_ptr ? common::cuda::Cast<float>(weight_ptr[c]) : 1.0f;
    const float beta = bias_ptr ? common::cuda::Cast<float>(bias_ptr[c]) : 0.0f;
    const float x = common::cuda::Cast<float>(in_ptr[idx]);
    const float y = __fmaf_rn((x - mean) * invstd, gamma, beta);
    out_ptr[idx] = common::cuda::Cast<TData>(y);
  }
}

template <int BLOCK_SIZE, typename TIn, typename TGrad, typename TParam>
__global__ void BatchNorm2dBackwardReduceSingleBlockKernel(
    const TIn *__restrict__ in_ptr, const TGrad *__restrict__ go_ptr,
    const float *__restrict__ save_mean_ptr,
    const float *__restrict__ save_invstd_ptr,
    float *__restrict__ grad_mean_out, float *__restrict__ k_coeff_out,
    TParam *__restrict__ grad_weight_ptr, TParam *__restrict__ grad_bias_ptr,
    int64_t n_batch, int64_t channels, int64_t hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_s1;
  __shared__ typename BlockReduce::TempStorage temp_s2;

  const int64_t c = blockIdx.x;
  if (c >= channels) {
    return;
  }
  const int64_t m_count = n_batch * hw;
  const float mean_c = save_mean_ptr[c];

  float local_s1 = 0.0f;
  float local_s2 = 0.0f;
  for (int64_t i = threadIdx.x; i < m_count; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    const float dy = common::cuda::Cast<float>(go_ptr[offset]);
    const float x = common::cuda::Cast<float>(in_ptr[offset]);
    local_s1 += dy;
    local_s2 += dy * (x - mean_c);
  }

  const float sum_dy_f = BlockReduce(temp_s1).Sum(local_s1);
  const float dot_p_f = BlockReduce(temp_s2).Sum(local_s2);

  if (threadIdx.x == 0) {
    const double sum_dy = static_cast<double>(sum_dy_f);
    const double dot_p = static_cast<double>(dot_p_f);
    const double invstd_d = static_cast<double>(save_invstd_ptr[c]);
    const double inv_m = 1.0 / static_cast<double>(m_count);
    if (grad_mean_out != nullptr) {
      grad_mean_out[c] = static_cast<float>(sum_dy * inv_m);
    }
    if (k_coeff_out != nullptr) {
      k_coeff_out[c] = static_cast<float>(dot_p * invstd_d * invstd_d * inv_m);
    }
    if (grad_bias_ptr != nullptr) {
      grad_bias_ptr[c] = common::cuda::Cast<TParam>(sum_dy_f);
    }
    if (grad_weight_ptr != nullptr) {
      grad_weight_ptr[c] =
          common::cuda::Cast<TParam>(static_cast<float>(dot_p * invstd_d));
    }
  }
}

template <int BLOCK_SIZE, typename TIn, typename TGrad>
__global__ void BatchNorm2dBackwardReduceStage1Kernel(
    const TIn *__restrict__ in_ptr, const TGrad *__restrict__ go_ptr,
    const float *__restrict__ save_mean_ptr, float *__restrict__ partial_s1,
    float *__restrict__ partial_s2, int64_t n_batch, int64_t channels,
    int64_t hw, int tiles) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_s1;
  __shared__ typename BlockReduce::TempStorage temp_s2;

  const int64_t c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= channels || t >= tiles) {
    return;
  }
  const int64_t m_count = n_batch * hw;
  const int64_t items_per_tile = (m_count + tiles - 1) / tiles;
  const int64_t tile_start = static_cast<int64_t>(t) * items_per_tile;
  const int64_t tile_end = tile_start + items_per_tile < m_count
                               ? tile_start + items_per_tile
                               : m_count;
  const float mean_c = save_mean_ptr[c];

  float local_s1 = 0.0f;
  float local_s2 = 0.0f;
  for (int64_t i = tile_start + threadIdx.x; i < tile_end; i += BLOCK_SIZE) {
    const int64_t n = i / hw;
    const int64_t s = i % hw;
    const int64_t offset = (n * channels + c) * hw + s;
    const float dy = common::cuda::Cast<float>(go_ptr[offset]);
    const float x = common::cuda::Cast<float>(in_ptr[offset]);
    local_s1 += dy;
    local_s2 += dy * (x - mean_c);
  }

  const float block_s1 = BlockReduce(temp_s1).Sum(local_s1);
  const float block_s2 = BlockReduce(temp_s2).Sum(local_s2);
  if (threadIdx.x == 0) {
    const int64_t out_idx = c * tiles + t;
    partial_s1[out_idx] = block_s1;
    partial_s2[out_idx] = block_s2;
  }
}

template <typename TParam>
__global__ void BatchNorm2dBackwardReduceStage2Kernel(
    const float *__restrict__ partial_s1, const float *__restrict__ partial_s2,
    const float *__restrict__ save_invstd_ptr,
    float *__restrict__ grad_mean_out, float *__restrict__ k_coeff_out,
    TParam *__restrict__ grad_weight_ptr, TParam *__restrict__ grad_bias_ptr,
    int64_t channels, int64_t m_count, int tiles) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double sum_dy = 0.0;
  double dot_p = 0.0;
  const float *r1 = partial_s1 + c * tiles;
  const float *r2 = partial_s2 + c * tiles;
  for (int t = 0; t < tiles; ++t) {
    sum_dy += static_cast<double>(r1[t]);
    dot_p += static_cast<double>(r2[t]);
  }
  const double invstd_d = static_cast<double>(save_invstd_ptr[c]);
  const double inv_m = 1.0 / static_cast<double>(m_count);

  if (grad_mean_out != nullptr) {
    grad_mean_out[c] = static_cast<float>(sum_dy * inv_m);
  }
  if (k_coeff_out != nullptr) {
    k_coeff_out[c] = static_cast<float>(dot_p * invstd_d * invstd_d * inv_m);
  }
  if (grad_bias_ptr != nullptr) {
    grad_bias_ptr[c] = common::cuda::Cast<TParam>(static_cast<float>(sum_dy));
  }
  if (grad_weight_ptr != nullptr) {
    grad_weight_ptr[c] =
        common::cuda::Cast<TParam>(static_cast<float>(dot_p * invstd_d));
  }
}

template <typename TIn, typename TGrad, typename TParam>
__global__ void BatchNorm2dBackwardInputKernel(
    const TIn *__restrict__ in_ptr, const TGrad *__restrict__ go_ptr,
    const TParam *__restrict__ weight_ptr,
    const float *__restrict__ save_mean_ptr,
    const float *__restrict__ save_invstd_ptr,
    const float *__restrict__ grad_mean_ptr,
    const float *__restrict__ k_coeff_ptr, TGrad *__restrict__ gi_ptr,
    int64_t total_elems, int64_t channels, int64_t hw, bool training) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems; idx += grid_stride) {
    const int64_t c = (idx / hw) % channels;
    const float invstd_c = save_invstd_ptr[c];
    const float gamma =
        weight_ptr ? common::cuda::Cast<float>(weight_ptr[c]) : 1.0f;
    const float scale = gamma * invstd_c;
    const float dy = common::cuda::Cast<float>(go_ptr[idx]);

    float dx = 0.0f;
    if (training) {
      const float mean_c = save_mean_ptr[c];
      const float x = common::cuda::Cast<float>(in_ptr[idx]);
      dx = (dy - grad_mean_ptr[c] - (x - mean_c) * k_coeff_ptr[c]) * scale;
    } else {
      dx = dy * scale;
    }
    gi_ptr[idx] = common::cuda::Cast<TGrad>(dx);
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t n_batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t m_count = n_batch * hw;
  CHECK_GT(channels, 0);
  CHECK_GT(m_count, 0);
  if (training && running_var != nullptr) {
    CHECK_GT(m_count, 1)
        << "BatchNorm2d requires more than 1 value per channel in training";
  }
  if (!training) {
    CHECK_NE(running_mean, nullptr);
    CHECK_NE(running_var, nullptr);
  }
  if (weight && bias) {
    CHECK_EQ(static_cast<int>(weight->Dtype()),
             static_cast<int>(bias->Dtype()));
  }
  if (running_mean && running_var) {
    CHECK_EQ(static_cast<int>(running_mean->Dtype()),
             static_cast<int>(running_var->Dtype()));
  }

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device);

  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const DataType stat_dtype =
      running_mean ? running_mean->Dtype() : DataType::kFLOAT32;
  const DataType param_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);

#ifdef USE_CUDNN
  const int cudnn_bn_mode = GetCudnnBatchNormMode();
  const bool cudnn_fwd_enabled =
      training ? (cudnn_bn_mode >= 1 && m_count > 1) : (cudnn_bn_mode >= 2);
  const bool use_cudnn =
      cudnn_fwd_enabled && weight && bias && running_mean && running_var &&
      eps >= static_cast<float>(CUDNN_BN_MIN_EPSILON) &&
      stat_dtype == DataType::kFLOAT32 && param_dtype == DataType::kFLOAT32 &&
      SupportsCudnnBnDataType(input->Dtype(), device) &&
      input->NumElements() <= std::numeric_limits<int>::max();
  if (training && use_cudnn) {
    const cudnnDataType_t cudnn_dt = ToCudnnBnDataType(input->Dtype());
    const float one = 1.0f;
    const float zero = 0.0f;
    const PersistentBnPolicy persist_policy = GetPersistentBnPolicy();
    if (persist_policy != PersistentBnPolicy::kDisabled) {
      const PersistentBnSupportKey support_key{
          .dev_idx = device.index(),
          .data_dt = static_cast<int>(cudnn_dt),
          .n = dims[0],
          .c = dims[1],
          .h = dims[2],
          .w = dims[3],
      };
      const bool is_fallback_test =
          (persist_policy == PersistentBnPolicy::kForceFallbackTest);
      const bool skip_persistent =
          !is_fallback_test && IsKnownUnsupportedPersistentBn(support_key);
      if (!skip_persistent) {
        auto [desc, desc_st] = GetCachedBatchNormDescriptors(
            device, dims, cudnn_dt, CUDNN_BATCHNORM_SPATIAL_PERSISTENT);
        if (desc_st == CUDNN_STATUS_SUCCESS) {
          // Always back up running stats before attempting SPATIAL_PERSISTENT
          // so CUDNN_STATUS_NOT_SUPPORTED rolls back deterministically.
          const size_t stat_bytes =
              static_cast<size_t>(channels) * sizeof(float);
          float *stat_backup = nullptr;
          CUDA_CHECK(cudaMallocAsync(&stat_backup, 2 * stat_bytes, stream));
          CUDA_CHECK(cudaMemcpyAsync(stat_backup, running_mean->DataPtr(),
                                     stat_bytes, cudaMemcpyDeviceToDevice,
                                     stream));
          CUDA_CHECK(cudaMemcpyAsync(stat_backup + channels,
                                     running_var->DataPtr(), stat_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
          cudnnStatus_t st = CUDNN_STATUS_SUCCESS;
          if (is_fallback_test) {
            // Corrupt stats so spatial fallback proves rollback restored
            // them.
            CUDA_CHECK(cudaMemsetAsync(running_mean->DataPtr(), 0x7f,
                                       stat_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(running_var->DataPtr(), 0x7f, stat_bytes,
                                       stream));
            st = CUDNN_STATUS_NOT_SUPPORTED;
          } else {
            st = cudnnBatchNormalizationForwardTraining(
                GetCudnnHandle(device, stream),
                CUDNN_BATCHNORM_SPATIAL_PERSISTENT, &one, &zero, desc->data,
                input->DataPtr(), desc->data, output->DataPtr(), desc->params,
                weight->DataPtr(), bias->DataPtr(), momentum,
                running_mean->DataPtr(), running_var->DataPtr(),
                std::max<double>(eps, CUDNN_BN_MIN_EPSILON),
                save_mean->DataPtr(), save_invstd->DataPtr());
          }
          if (st == CUDNN_STATUS_SUCCESS) {
            CUDA_CHECK(cudaFreeAsync(stat_backup, stream));
            return {output, save_mean, save_invstd, 2};
          }
          if (st == CUDNN_STATUS_NOT_SUPPORTED) {
            CHECK_EQ(cudaPeekAtLastError(), cudaSuccess);
            CUDA_CHECK(cudaMemcpyAsync(running_mean->DataPtr(), stat_backup,
                                       stat_bytes, cudaMemcpyDeviceToDevice,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(running_var->DataPtr(),
                                       stat_backup + channels, stat_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaFreeAsync(stat_backup, stream));
            if (!is_fallback_test) {
              MarkUnsupportedPersistentBn(support_key);
            }
          } else {
            CUDA_CHECK(cudaFreeAsync(stat_backup, stream));
            CUDNN_CHECK(st);
          }
        } else if (desc_st == CUDNN_STATUS_NOT_SUPPORTED) {
          if (!is_fallback_test) {
            MarkUnsupportedPersistentBn(support_key);
          }
        } else {
          CUDNN_CHECK(desc_st);
        }
      }
    }
    auto [desc, desc_st] = GetCachedBatchNormDescriptors(
        device, dims, cudnn_dt, CUDNN_BATCHNORM_SPATIAL);
    CUDNN_CHECK(desc_st);
    CUDNN_CHECK(cudnnBatchNormalizationForwardTraining(
        GetCudnnHandle(device, stream), CUDNN_BATCHNORM_SPATIAL, &one, &zero,
        desc->data, input->DataPtr(), desc->data, output->DataPtr(),
        desc->params, weight->DataPtr(), bias->DataPtr(), momentum,
        running_mean->DataPtr(), running_var->DataPtr(),
        std::max<double>(eps, CUDNN_BN_MIN_EPSILON), save_mean->DataPtr(),
        save_invstd->DataPtr()));
    return {output, save_mean, save_invstd, 1};
  }
#endif

  const int tiles = training ? ChooseBnTiles(channels, m_count) : 1;
  void *fwd_ws = nullptr;
  if (training && tiles > 1) {
    const size_t ws_bytes = static_cast<size_t>(channels) * sizeof(double) +
                            static_cast<size_t>(channels) *
                                static_cast<size_t>(tiles) * sizeof(float);
    CUDA_CHECK(cudaMallocAsync(&fwd_ws, ws_bytes, stream));
  }

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), stat_dtype},
      [&]<typename TData, typename TStat>() {
        const TData *in_ptr = static_cast<const TData *>(input->DataPtr());
        float *mean_ptr = static_cast<float *>(save_mean->DataPtr());
        float *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());
        TStat *rm_ptr = running_mean
                            ? static_cast<TStat *>(running_mean->DataPtr())
                            : nullptr;
        TStat *rv_ptr = running_var
                            ? static_cast<TStat *>(running_var->DataPtr())
                            : nullptr;

        if (training) {
          if (tiles == 1) {
            BatchNorm2dStatsTrainSingleBlockKernel<kBnBlockSize, TData, TStat>
                <<<static_cast<unsigned int>(channels), kBnBlockSize, 0,
                   stream>>>(in_ptr, mean_ptr, invstd_ptr, rm_ptr, rv_ptr,
                             n_batch, channels, hw, momentum, eps);
          } else {
            double *mean_d_buf = static_cast<double *>(fwd_ws);
            float *partial_buf =
                reinterpret_cast<float *>(mean_d_buf + channels);
            const dim3 grid_s1(static_cast<unsigned int>(channels),
                               static_cast<unsigned int>(tiles));
            const int grid_s2 = static_cast<int>(CEIL_DIV(channels, 256));
            BatchNorm2dStatsSumStage1Kernel<kBnBlockSize, TData>
                <<<grid_s1, kBnBlockSize, 0, stream>>>(
                    in_ptr, partial_buf, n_batch, channels, hw, tiles);
            BatchNorm2dStatsMeanStage2Kernel<<<grid_s2, 256, 0, stream>>>(
                partial_buf, mean_d_buf, mean_ptr, channels, m_count, tiles);
            BatchNorm2dStatsVarStage1Kernel<kBnBlockSize, TData>
                <<<grid_s1, kBnBlockSize, 0, stream>>>(in_ptr, mean_ptr,
                                                       partial_buf, n_batch,
                                                       channels, hw, tiles);
            BatchNorm2dStatsVarStage2Kernel<TStat><<<grid_s2, 256, 0, stream>>>(
                partial_buf, mean_d_buf, invstd_ptr, rm_ptr, rv_ptr, channels,
                m_count, tiles, momentum, eps);
          }
        } else {
          const int grid_c = static_cast<int>(CEIL_DIV(channels, 256));
          BatchNorm2dStatsEvalKernel<TStat><<<grid_c, 256, 0, stream>>>(
              rm_ptr, rv_ptr, mean_ptr, invstd_ptr, channels, eps);
        }
      },
      "CUDA BatchNorm2dForwardStats");

  if (fwd_ws != nullptr) {
    CUDA_CHECK(cudaFreeAsync(fwd_ws, stream));
  }

#ifdef USE_CUDNN
  // Keep the saved fixed statistics for backward through an eval-mode module.
  if (!training && use_cudnn) {
    auto [desc, desc_st] = GetCachedBatchNormDescriptors(
        device, dims, ToCudnnBnDataType(input->Dtype()),
        CUDNN_BATCHNORM_SPATIAL);
    CUDNN_CHECK(desc_st);
    const float one = 1.0f;
    const float zero = 0.0f;
    CUDNN_CHECK(cudnnBatchNormalizationForwardInference(
        GetCudnnHandle(device, stream), CUDNN_BATCHNORM_SPATIAL, &one, &zero,
        desc->data, input->DataPtr(), desc->data, output->DataPtr(),
        desc->params, weight->DataPtr(), bias->DataPtr(),
        running_mean->DataPtr(), running_var->DataPtr(),
        std::max<double>(eps, CUDNN_BN_MIN_EPSILON)));
    return {output, save_mean, save_invstd, 1};
  }
#endif

  const int64_t total_elems = static_cast<int64_t>(input->NumElements());
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(total_elems, block), 65535));

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), param_dtype},
      [&]<typename TData, typename TParam>() {
        BatchNorm2dNormalizeForwardKernel<TData, TParam>
            <<<grid, block, 0, stream>>>(
                static_cast<const TData *>(input->DataPtr()),
                weight ? static_cast<const TParam *>(weight->DataPtr())
                       : nullptr,
                bias ? static_cast<const TParam *>(bias->DataPtr()) : nullptr,
                static_cast<const float *>(save_mean->DataPtr()),
                static_cast<const float *>(save_invstd->DataPtr()),
                static_cast<TData *>(output->DataPtr()), total_elems, channels,
                hw);
      },
      "CUDA BatchNorm2dForwardNormalize");

  return {output, save_mean, save_invstd, 0};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training,
                    bool need_input_grad, bool need_weight_grad,
                    bool need_bias_grad, float eps, int forward_cudnn_bn_mode) {
  (void)eps;
  (void)forward_cudnn_bn_mode;
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK(grad_output->Dims() == dims);
  const int64_t n_batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t m_count = n_batch * hw;

  auto device = grad_output->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  std::shared_ptr<Tensor> grad_input =
      need_input_grad
          ? std::make_shared<Tensor>(dims, grad_output->Dtype(), device)
          : nullptr;
  const DataType param_dtype = weight ? weight->Dtype() : grad_output->Dtype();
  std::shared_ptr<Tensor> grad_weight =
      need_weight_grad
          ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     param_dtype, device)
          : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      need_bias_grad ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                                param_dtype, device)
                     : nullptr;

#ifdef USE_CUDNN
  const bool use_cudnn_bwd =
      forward_cudnn_bn_mode > 0 && GetCudnnBatchNormMode() >= 3 && training &&
      channels > 0 && m_count > 1 && weight != nullptr &&
      eps >= static_cast<float>(CUDNN_BN_MIN_EPSILON) &&
      SupportsCudnnBnDataType(input->Dtype(), device) &&
      grad_output->Dtype() == input->Dtype() &&
      weight->Dtype() == DataType::kFLOAT32 &&
      save_mean->Dtype() == DataType::kFLOAT32 &&
      save_invstd->Dtype() == DataType::kFLOAT32 &&
      input->NumElements() <= std::numeric_limits<int>::max() &&
      (need_input_grad || need_weight_grad || need_bias_grad);
  if (use_cudnn_bwd) {
    const cudnnBatchNormMode_t bn_mode =
        (forward_cudnn_bn_mode == 2) ? CUDNN_BATCHNORM_SPATIAL_PERSISTENT
                                     : CUDNN_BATCHNORM_SPATIAL;
    auto [desc, desc_st] = GetCachedBatchNormDescriptors(
        device, dims, ToCudnnBnDataType(input->Dtype()), bn_mode);
    cudnnStatus_t st = desc_st;
    if (st == CUDNN_STATUS_SUCCESS) {
      void *dx_scratch = nullptr;
      void *dw_scratch = nullptr;
      void *db_scratch = nullptr;
      const size_t data_bytes =
          input->NumElements() * kDataTypeToSize.at(input->Dtype());
      const size_t param_bytes = static_cast<size_t>(channels) * sizeof(float);
      if (!need_input_grad) {
        CUDA_CHECK(cudaMallocAsync(&dx_scratch, data_bytes, stream));
      }
      if (!need_weight_grad) {
        CUDA_CHECK(cudaMallocAsync(&dw_scratch, param_bytes, stream));
      }
      if (!need_bias_grad) {
        CUDA_CHECK(cudaMallocAsync(&db_scratch, param_bytes, stream));
      }
      void *dx_ptr = need_input_grad ? grad_input->DataPtr() : dx_scratch;
      void *dw_ptr = need_weight_grad ? grad_weight->DataPtr() : dw_scratch;
      void *db_ptr = need_bias_grad ? grad_bias->DataPtr() : db_scratch;

      const float one = 1.0f;
      const float zero = 0.0f;
      if (GetPersistentBnPolicy() ==
          PersistentBnPolicy::kForceBackwardFallbackTest) {
        st = CUDNN_STATUS_NOT_SUPPORTED;
      } else {
        st = cudnnBatchNormalizationBackward(
            GetCudnnHandle(device, stream), bn_mode, &one, &zero, &one, &zero,
            desc->data, input->DataPtr(), desc->data, grad_output->DataPtr(),
            desc->data, dx_ptr, desc->params, weight->DataPtr(), dw_ptr, db_ptr,
            std::max<double>(eps, CUDNN_BN_MIN_EPSILON), save_mean->DataPtr(),
            save_invstd->DataPtr());
      }

      if (dx_scratch != nullptr) {
        CUDA_CHECK(cudaFreeAsync(dx_scratch, stream));
      }
      if (dw_scratch != nullptr) {
        CUDA_CHECK(cudaFreeAsync(dw_scratch, stream));
      }
      if (db_scratch != nullptr) {
        CUDA_CHECK(cudaFreeAsync(db_scratch, stream));
      }
      if (st == CUDNN_STATUS_SUCCESS) {
        return {grad_input, grad_weight, grad_bias,
                (bn_mode == CUDNN_BATCHNORM_SPATIAL_PERSISTENT) ? 2 : 1};
      }
      if (st == CUDNN_STATUS_NOT_SUPPORTED) {
        CHECK_EQ(cudaPeekAtLastError(), cudaSuccess);
      } else {
        CUDNN_CHECK(st);
      }
    } else if (st == CUDNN_STATUS_NOT_SUPPORTED) {
      CHECK_EQ(cudaPeekAtLastError(), cudaSuccess);
    } else {
      CUDNN_CHECK(st);
    }
  }
#endif

  // Custom backward fallback for mode < 3, custom forward, eval mode,
  // m_count <= 1, unsupported dtype, mismatched grad dtype, tiny eps, or
  // affine=false.
  const bool need_stats_for_input = (need_input_grad && training);
  const bool need_reduce =
      need_stats_for_input || need_weight_grad || need_bias_grad;
  const int tiles = need_reduce ? ChooseBnTiles(channels, m_count) : 1;

  size_t ws_floats = 0;
  if (need_stats_for_input) {
    ws_floats += static_cast<size_t>(2 * channels);
  }
  if (need_reduce && tiles > 1) {
    ws_floats += static_cast<size_t>(2 * channels) * static_cast<size_t>(tiles);
  }
  float *bwd_ws = nullptr;
  if (ws_floats > 0) {
    CUDA_CHECK(cudaMallocAsync(&bwd_ws, ws_floats * sizeof(float), stream));
  }

  float *grad_mean_ws = need_stats_for_input ? bwd_ws : nullptr;
  float *k_coeff_ws = need_stats_for_input ? (bwd_ws + channels) : nullptr;
  float *partial_s1 = (need_reduce && tiles > 1)
                          ? (bwd_ws + (need_stats_for_input ? 2 * channels : 0))
                          : nullptr;
  float *partial_s2 =
      (need_reduce && tiles > 1) ? (partial_s1 + channels * tiles) : nullptr;

  const int64_t total_elems = static_cast<int64_t>(grad_output->NumElements());
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(total_elems, block), 65535));

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), grad_output->Dtype(), param_dtype},
      [&]<typename TIn, typename TGrad, typename TParam>() {
        const TIn *in_ptr = static_cast<const TIn *>(input->DataPtr());
        const TGrad *go_ptr =
            static_cast<const TGrad *>(grad_output->DataPtr());
        const float *mean_ptr =
            static_cast<const float *>(save_mean->DataPtr());
        const float *invstd_ptr =
            static_cast<const float *>(save_invstd->DataPtr());
        TParam *gw_ptr = grad_weight
                             ? static_cast<TParam *>(grad_weight->DataPtr())
                             : nullptr;
        TParam *gb_ptr =
            grad_bias ? static_cast<TParam *>(grad_bias->DataPtr()) : nullptr;

        if (need_reduce) {
          if (tiles == 1) {
            BatchNorm2dBackwardReduceSingleBlockKernel<kBnBlockSize, TIn, TGrad,
                                                       TParam>
                <<<static_cast<unsigned int>(channels), kBnBlockSize, 0,
                   stream>>>(in_ptr, go_ptr, mean_ptr, invstd_ptr, grad_mean_ws,
                             k_coeff_ws, gw_ptr, gb_ptr, n_batch, channels, hw);
          } else {
            const dim3 grid_s1(static_cast<unsigned int>(channels),
                               static_cast<unsigned int>(tiles));
            const int grid_s2 = static_cast<int>(CEIL_DIV(channels, 256));
            BatchNorm2dBackwardReduceStage1Kernel<kBnBlockSize, TIn, TGrad>
                <<<grid_s1, kBnBlockSize, 0, stream>>>(
                    in_ptr, go_ptr, mean_ptr, partial_s1, partial_s2, n_batch,
                    channels, hw, tiles);
            BatchNorm2dBackwardReduceStage2Kernel<TParam>
                <<<grid_s2, 256, 0, stream>>>(
                    partial_s1, partial_s2, invstd_ptr, grad_mean_ws,
                    k_coeff_ws, gw_ptr, gb_ptr, channels, m_count, tiles);
          }
        }

        if (need_input_grad) {
          BatchNorm2dBackwardInputKernel<TIn, TGrad, TParam>
              <<<grid, block, 0, stream>>>(
                  in_ptr, go_ptr,
                  weight ? static_cast<const TParam *>(weight->DataPtr())
                         : nullptr,
                  mean_ptr, invstd_ptr, grad_mean_ws, k_coeff_ws,
                  static_cast<TGrad *>(grad_input->DataPtr()), total_elems,
                  channels, hw, training);
        }
      },
      "CUDA BatchNorm2dBackward");

  if (bwd_ws != nullptr) {
    CUDA_CHECK(cudaFreeAsync(bwd_ws, stream));
  }

  return {grad_input, grad_weight, grad_bias, 0};
}

namespace {

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dForwardDispatch(std::shared_ptr<Tensor> input,
                           std::shared_ptr<Tensor> weight,
                           std::shared_ptr<Tensor> bias,
                           std::shared_ptr<Tensor> running_mean,
                           std::shared_ptr<Tensor> running_var, bool training,
                           float momentum, float eps) {
  return BatchNorm2dForward(input, weight, bias, running_mean, running_var,
                            training, momentum, eps);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dBackwardDispatch(std::shared_ptr<Tensor> input,
                            std::shared_ptr<Tensor> grad_output,
                            std::shared_ptr<Tensor> weight,
                            std::shared_ptr<Tensor> save_mean,
                            std::shared_ptr<Tensor> save_invstd, bool training,
                            bool need_input_grad, bool need_weight_grad,
                            bool need_bias_grad, float eps,
                            int forward_cudnn_bn_mode) {
  return BatchNorm2dBackward(input, grad_output, weight, save_mean, save_invstd,
                             training, need_input_grad, need_weight_grad,
                             need_bias_grad, eps, forward_cudnn_bn_mode);
}

}  // namespace

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name##Dispatch)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
