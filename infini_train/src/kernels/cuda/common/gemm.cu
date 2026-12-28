#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cublasLt.h>

namespace infini_train::kernels::cuda {

namespace {

cublasOperation_t ToCublasOperation(GemmTranspose op) {
  switch (op) {
    case GemmTranspose::kNoTranspose:
      return CUBLAS_OP_N;
    case GemmTranspose::kTranspose:
      return CUBLAS_OP_T;
  }
  LOG(FATAL) << "Gemm: unsupported transpose flag " << static_cast<int>(op);
  return CUBLAS_OP_N;  // unreachable
}

cudaDataType_t ToCudaDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDA_R_32F;
    case DataType::kBFLOAT16:
      return CUDA_R_16BF;
    case DataType::kFLOAT16:
      return CUDA_R_16F;
    default:
      LOG(FATAL) << "Gemm: unsupported DataType " << static_cast<int>(dt);
      return CUDA_R_32F;  // unreachable
  }
}

}  // namespace

namespace {

constexpr int64_t kSplitMNMinDim = 8192;
constexpr int64_t kSplitMNMinKTrigger = 32768;
constexpr int64_t kSplitMNMinChunk = 512;
constexpr int64_t kSplitKLargeMinK = 32768;
constexpr int64_t kSplitKLargeMinKRatio = 8;
constexpr size_t kSplitKLargeMaxWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
constexpr int64_t kSplitKSmallMinK = 2048;
constexpr int64_t kSplitKSmallMaxOutElems = 4LL * 1024LL * 1024LL;
constexpr size_t kSplitKSmallMaxWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int64_t kSplitKMinChunk = 1024;
constexpr size_t kGemmPlanMaxCacheEntries = 4096;
constexpr int64_t kSplitKMaxReduceGrid = 65535;
constexpr float kGemmPlanMinSpeedupRatio = 0.97f;

struct GemmPlan {
  enum class Mode : uint8_t {
    kUnset = 0,
    kDirect = 1,
    kSplitM = 2,
    kSplitN = 3,
    kSplitK = 4,
  };
  Mode mode = Mode::kUnset;
  int splits = 1;
};

struct GemmPlanCacheKey {
  int device_index = 0;
  int trans_a = 0;
  int trans_b = 0;
  int input_dtype = 0;
  int output_dtype = 0;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;

  bool operator==(const GemmPlanCacheKey &o) const = default;
};

struct GemmPlanCacheKeyHash {
  size_t operator()(const GemmPlanCacheKey &k) const noexcept {
    size_t h = 0;
    auto mix = [&](size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<size_t>(k.device_index));
    mix(static_cast<size_t>(k.trans_a));
    mix(static_cast<size_t>(k.trans_b));
    mix(static_cast<size_t>(k.input_dtype));
    mix(static_cast<size_t>(k.output_dtype));
    mix(static_cast<size_t>(k.m));
    mix(static_cast<size_t>(k.n));
    mix(static_cast<size_t>(k.k));
    mix(static_cast<size_t>(k.lda));
    mix(static_cast<size_t>(k.ldb));
    mix(static_cast<size_t>(k.ldc));
    return h;
  }
};

struct GemmPlanState {
  std::mutex mutex;
  std::unordered_map<GemmPlanCacheKey, GemmPlan, GemmPlanCacheKeyHash> cache;
};

GemmPlanState &GetGemmPlanState() {
  static GemmPlanState *state = new GemmPlanState();
  return *state;
}

template <typename T, int N>
struct __align__(sizeof(T) * N) SplitKVec {
  T val[N];
};

template <int kVec, typename TOut>
__global__ void ReduceSplitKContigKernel(const float *__restrict__ partial,
                                         TOut *__restrict__ out,
                                         int64_t num_vecs, int split_k) {
  const auto *in_v = reinterpret_cast<const SplitKVec<float, kVec> *>(partial);
  auto *out_v = reinterpret_cast<SplitKVec<TOut, kVec> *>(out);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    float acc[kVec];
    const auto first = in_v[i];
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      acc[j] = first.val[j];
    }
    for (int s = 1; s < split_k; ++s) {
      const auto v = in_v[i + static_cast<int64_t>(s) * num_vecs];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        acc[j] += v.val[j];
      }
    }
    SplitKVec<TOut, kVec> res;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      res.val[j] = infini_train::common::cuda::Cast<TOut>(acc[j]);
    }
    out_v[i] = res;
  }
}

template <typename TOut>
__global__ void ReduceSplitKGeneralKernel(const float *__restrict__ partial,
                                          TOut *__restrict__ out, int64_t m,
                                          int64_t n, int64_t ldc, int split_k) {
  const int64_t total = m * n;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const int64_t col = i / m;
    const int64_t row = i - col * m;
    float acc = partial[i];
    for (int s = 1; s < split_k; ++s) {
      acc += partial[i + static_cast<int64_t>(s) * total];
    }
    out[col * ldc + row] = infini_train::common::cuda::Cast<TOut>(acc);
  }
}

void LaunchReduceSplitK(const float *partial, void *out, DataType out_dtype,
                        int m, int n, int ldc, int split_k,
                        cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
  constexpr int kThreads = 256;
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                               DataType::kFLOAT16>(
      out_dtype,
      [&]<typename TOut>() {
        auto *out_ptr = static_cast<TOut *>(out);
        if (ldc == m && (total % 4) == 0 &&
            (reinterpret_cast<uintptr_t>(partial) % 16ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(out_ptr) % (sizeof(TOut) * 4ULL)) ==
                0ULL) {
          const int64_t num_vecs = total / 4;
          const int blocks = static_cast<int>(std::min<int64_t>(
              (num_vecs + kThreads - 1) / kThreads, kSplitKMaxReduceGrid));
          ReduceSplitKContigKernel<4, TOut><<<blocks, kThreads, 0, stream>>>(
              partial, out_ptr, num_vecs, split_k);
        } else {
          const int blocks = static_cast<int>(std::min<int64_t>(
              (total + kThreads - 1) / kThreads, kSplitKMaxReduceGrid));
          ReduceSplitKGeneralKernel<TOut><<<blocks, kThreads, 0, stream>>>(
              partial, out_ptr, m, n, ldc, split_k);
        }
      },
      "CUDA ReduceSplitK");
  CUDA_CHECK(cudaGetLastError());
}

bool RunGemmWithSplitK(cublasHandle_t blas_handle, cudaStream_t cuda_stream,
                       cublasOperation_t trans_a, cublasOperation_t trans_b,
                       cudaDataType_t type_a, cudaDataType_t type_b,
                       cudaDataType_t type_c, const GemmParams &p, int split_k,
                       float *workspace) {
  if (split_k <= 1) {
    return cublasGemmEx(blas_handle, trans_a, trans_b, p.m, p.n, p.k, &p.alpha,
                        p.A, type_a, p.lda, p.B, type_b, p.ldb, &p.beta, p.C,
                        type_c, p.ldc, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
  }
  const int kc = (p.k / split_k) & ~15;
  if (kc < kSplitKMinChunk) {
    return false;
  }
  const int k_rem = p.k - split_k * kc;
  const int64_t stride_a =
      (trans_a == CUBLAS_OP_N) ? static_cast<int64_t>(kc) * p.lda : kc;
  const int64_t stride_b =
      (trans_b == CUBLAS_OP_N) ? kc : static_cast<int64_t>(kc) * p.ldb;
  const int64_t slice_elems = static_cast<int64_t>(p.m) * p.n;
  const float zero_beta = 0.0f;
  if (cublasGemmStridedBatchedEx(
          blas_handle, trans_a, trans_b, p.m, p.n, kc, &p.alpha, p.A, type_a,
          p.lda, stride_a, p.B, type_b, p.ldb, stride_b, &zero_beta, workspace,
          CUDA_R_32F, p.m, slice_elems, split_k, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  if (k_rem > 0) {
    const size_t elem_bytes = kDataTypeToSize.at(p.input_dtype);
    const char *a_tail = static_cast<const char *>(p.A) +
                         static_cast<size_t>(split_k) *
                             static_cast<size_t>(stride_a) * elem_bytes;
    const char *b_tail = static_cast<const char *>(p.B) +
                         static_cast<size_t>(split_k) *
                             static_cast<size_t>(stride_b) * elem_bytes;
    const float one_beta = 1.0f;
    // Accumulate tail into slice 0 in FP32 before final reduction/cast.
    if (cublasGemmEx(blas_handle, trans_a, trans_b, p.m, p.n, k_rem, &p.alpha,
                     a_tail, type_a, p.lda, b_tail, type_b, p.ldb, &one_beta,
                     workspace, CUDA_R_32F, p.m, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
  }
  LaunchReduceSplitK(workspace, p.C, p.output_dtype, p.m, p.n, p.ldc, split_k,
                     cuda_stream);
  return true;
}

bool RunGemmWithSplitM(cublasHandle_t blas_handle, cublasOperation_t trans_a,
                       cublasOperation_t trans_b, cudaDataType_t type_a,
                       cudaDataType_t type_b, cudaDataType_t type_c,
                       const GemmParams &p, int splits) {
  const int mc = (p.m / splits) & ~15;
  if (mc < kSplitMNMinChunk) {
    return false;
  }
  const size_t in_bytes = kDataTypeToSize.at(p.input_dtype);
  const size_t out_bytes = kDataTypeToSize.at(p.output_dtype);
  const auto *a_base = static_cast<const char *>(p.A);
  auto *c_base = static_cast<char *>(p.C);
  const size_t a_row_stride = (trans_a == CUBLAS_OP_N)
                                  ? in_bytes
                                  : static_cast<size_t>(p.lda) * in_bytes;
  for (int i = 0; i < splits; ++i) {
    const int row_off = i * mc;
    const int cur_m = (i + 1 == splits) ? (p.m - row_off) : mc;
    const char *a_ptr = a_base + static_cast<size_t>(row_off) * a_row_stride;
    char *c_ptr = c_base + static_cast<size_t>(row_off) * out_bytes;
    if (cublasGemmEx(blas_handle, trans_a, trans_b, cur_m, p.n, p.k, &p.alpha,
                     a_ptr, type_a, p.lda, p.B, type_b, p.ldb, &p.beta, c_ptr,
                     type_c, p.ldc, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
  }
  return true;
}

bool RunGemmWithSplitN(cublasHandle_t blas_handle, cublasOperation_t trans_a,
                       cublasOperation_t trans_b, cudaDataType_t type_a,
                       cudaDataType_t type_b, cudaDataType_t type_c,
                       const GemmParams &p, int splits) {
  const int nc = (p.n / splits) & ~15;
  if (nc < kSplitMNMinChunk) {
    return false;
  }
  const size_t in_bytes = kDataTypeToSize.at(p.input_dtype);
  const size_t out_bytes = kDataTypeToSize.at(p.output_dtype);
  const auto *b_base = static_cast<const char *>(p.B);
  auto *c_base = static_cast<char *>(p.C);
  const size_t b_col_stride = (trans_b == CUBLAS_OP_N)
                                  ? static_cast<size_t>(p.ldb) * in_bytes
                                  : in_bytes;
  const size_t c_col_stride = static_cast<size_t>(p.ldc) * out_bytes;
  for (int i = 0; i < splits; ++i) {
    const int col_off = i * nc;
    const int cur_n = (i + 1 == splits) ? (p.n - col_off) : nc;
    const char *b_ptr = b_base + static_cast<size_t>(col_off) * b_col_stride;
    char *c_ptr = c_base + static_cast<size_t>(col_off) * c_col_stride;
    if (cublasGemmEx(blas_handle, trans_a, trans_b, p.m, cur_n, p.k, &p.alpha,
                     p.A, type_a, p.lda, b_ptr, type_b, p.ldb, &p.beta, c_ptr,
                     type_c, p.ldc, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
  }
  return true;
}

bool RunGemmPlan(cublasHandle_t blas_handle, cudaStream_t cuda_stream,
                 cublasOperation_t trans_a, cublasOperation_t trans_b,
                 cudaDataType_t type_a, cudaDataType_t type_b,
                 cudaDataType_t type_c, const GemmParams &p, GemmPlan plan,
                 float *workspace) {
  switch (plan.mode) {
    case GemmPlan::Mode::kSplitM:
      return RunGemmWithSplitM(blas_handle, trans_a, trans_b, type_a, type_b,
                               type_c, p, plan.splits);
    case GemmPlan::Mode::kSplitN:
      return RunGemmWithSplitN(blas_handle, trans_a, trans_b, type_a, type_b,
                               type_c, p, plan.splits);
    case GemmPlan::Mode::kSplitK:
      return RunGemmWithSplitK(blas_handle, cuda_stream, trans_a, trans_b,
                               type_a, type_b, type_c, p, plan.splits,
                               workspace);
    case GemmPlan::Mode::kDirect:
    case GemmPlan::Mode::kUnset:
    default:
      return cublasGemmEx(blas_handle, trans_a, trans_b, p.m, p.n, p.k,
                          &p.alpha, p.A, type_a, p.lda, p.B, type_b, p.ldb,
                          &p.beta, p.C, type_c, p.ldc, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
  }
}

bool TryOptimizedGemm(const Device &device, cublasHandle_t blas_handle,
                      cublasOperation_t trans_a, cublasOperation_t trans_b,
                      cudaDataType_t type_a, cudaDataType_t type_b,
                      cudaDataType_t type_c, const GemmParams &p) {
  if (StrideFeedback::Instance().PureViewOnly() || p.batch_count != 1 ||
      p.beta != 0.0f || p.m <= 0 || p.n <= 0 || p.k <= 0 || p.C == p.A ||
      p.C == p.B) {
    return false;
  }
  const int64_t max_mn = std::max<int64_t>(p.m, p.n);
  const int64_t out_elems =
      static_cast<int64_t>(p.m) * static_cast<int64_t>(p.n);
  const bool allow_split_mn = (p.m >= kSplitMNMinDim) ||
                              (p.n >= kSplitMNMinDim) ||
                              (p.k >= kSplitMNMinKTrigger);
  // Keep FP32 K-reduction order identical to baseline cuBLAS/mcBLAS to avoid
  // Split-K accumulation drift on compare_loss.py (<= 1e-5).
  const bool is_fp32 = (p.input_dtype == DataType::kFLOAT32);
  const bool allow_split_k_large =
      !is_fp32 && (p.k >= kSplitKLargeMinK) &&
      (static_cast<int64_t>(p.k) >= kSplitKLargeMinKRatio * max_mn);
  const bool allow_split_k_small =
      !is_fp32 && !allow_split_k_large && (p.k >= kSplitKSmallMinK) &&
      (out_elems <= kSplitKSmallMaxOutElems) &&
      (static_cast<int64_t>(p.k) * 2 >= 3 * max_mn);
  if (!allow_split_mn && !allow_split_k_large && !allow_split_k_small) {
    return false;
  }

  const GemmPlanCacheKey key{
      .device_index = static_cast<int>(device.index()),
      .trans_a = static_cast<int>(trans_a),
      .trans_b = static_cast<int>(trans_b),
      .input_dtype = static_cast<int>(p.input_dtype),
      .output_dtype = static_cast<int>(p.output_dtype),
      .m = p.m,
      .n = p.n,
      .k = p.k,
      .lda = p.lda,
      .ldb = p.ldb,
      .ldc = p.ldc,
  };

  auto &state = GetGemmPlanState();
  GemmPlan cached_plan;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.cache.find(key);
    if (it != state.cache.end()) {
      cached_plan = it->second;
    }
  }
  if (cached_plan.mode == GemmPlan::Mode::kDirect) {
    return false;
  }

  const size_t slice_bytes = static_cast<size_t>(out_elems) * sizeof(float);
  auto *impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  const cudaStream_t cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(stream)
          ->cuda_stream();

  if (cached_plan.mode == GemmPlan::Mode::kUnset) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cuda_stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
      return false;
    }

    std::array<GemmPlan, 12> candidates{};
    size_t num_candidates = 0;
    if (allow_split_mn) {
      for (int c : {2, 4, 8}) {
        if (((p.m / c) & ~15) >= kSplitMNMinChunk) {
          candidates[num_candidates++] = {GemmPlan::Mode::kSplitM, c};
        }
        if (((p.n / c) & ~15) >= kSplitMNMinChunk) {
          candidates[num_candidates++] = {GemmPlan::Mode::kSplitN, c};
        }
      }
    }
    int max_valid_sk = 1;
    if (allow_split_k_large || allow_split_k_small) {
      const size_t max_ws = allow_split_k_large ? kSplitKLargeMaxWorkspaceBytes
                                                : kSplitKSmallMaxWorkspaceBytes;
      const int max_sk = allow_split_k_large ? 16 : 4;
      for (int sk : {2, 4, 8, 16}) {
        if (sk <= max_sk && slice_bytes > 0 &&
            slice_bytes * static_cast<size_t>(sk) <= max_ws &&
            ((p.k / sk) & ~15) >= kSplitKMinChunk) {
          candidates[num_candidates++] = {GemmPlan::Mode::kSplitK, sk};
          max_valid_sk = sk;
        }
      }
    }
    if (num_candidates == 0) {
      std::lock_guard<std::mutex> lock(state.mutex);
      if (state.cache.size() >= kGemmPlanMaxCacheEntries) {
        state.cache.clear();
      }
      state.cache[key] = {GemmPlan::Mode::kDirect, 1};
      return false;
    }

    void *probe_ws = nullptr;
    if (max_valid_sk > 1) {
      impl->MallocAsync(
          &probe_ws, slice_bytes * static_cast<size_t>(max_valid_sk), stream);
    }
    constexpr int kWarmup = 2;
    constexpr int kTrials = 5;
    const double mnk = static_cast<double>(p.m) * static_cast<double>(p.n) *
                       static_cast<double>(p.k);
    const int inner_iters = (mnk < 1.6e10) ? 3 : 1;
    std::array<cudaEvent_t, kTrials + 1> events{};
    for (auto &ev : events) {
      CUDA_CHECK(cudaEventCreate(&ev));
    }
    auto measure = [&](GemmPlan plan) -> float {
      for (int w = 0; w < kWarmup; ++w) {
        if (!RunGemmPlan(blas_handle, cuda_stream, trans_a, trans_b, type_a,
                         type_b, type_c, p, plan,
                         static_cast<float *>(probe_ws))) {
          return -1.0f;
        }
      }
      CUDA_CHECK(cudaEventRecord(events[0], cuda_stream));
      for (int t = 0; t < kTrials; ++t) {
        for (int i = 0; i < inner_iters; ++i) {
          if (!RunGemmPlan(blas_handle, cuda_stream, trans_a, trans_b, type_a,
                           type_b, type_c, p, plan,
                           static_cast<float *>(probe_ws))) {
            return -1.0f;
          }
        }
        CUDA_CHECK(cudaEventRecord(events[t + 1], cuda_stream));
      }
      CUDA_CHECK(cudaEventSynchronize(events[kTrials]));
      std::array<float, kTrials> samples{};
      for (int t = 0; t < kTrials; ++t) {
        float ms = -1.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, events[t], events[t + 1]));
        samples[t] = ms / static_cast<float>(inner_iters);
      }
      std::sort(samples.begin(), samples.end());
      return samples[kTrials / 2];
    };

    GemmPlan best_plan{GemmPlan::Mode::kDirect, 1};
    const float base_ms = measure(best_plan);
    float best_ms = base_ms;
    if (base_ms > 0.0f) {
      for (size_t i = 0; i < num_candidates; ++i) {
        const float ms = measure(candidates[i]);
        if (ms > 0.0f && ms < best_ms &&
            ms < base_ms * kGemmPlanMinSpeedupRatio) {
          best_ms = ms;
          best_plan = candidates[i];
        }
      }
    }
    const bool ok =
        RunGemmPlan(blas_handle, cuda_stream, trans_a, trans_b, type_a, type_b,
                    type_c, p, best_plan, static_cast<float *>(probe_ws));
    for (auto &ev : events) {
      CUDA_CHECK(cudaEventDestroy(ev));
    }
    if (probe_ws != nullptr) {
      impl->FreeAsync(probe_ws, stream);
    }

    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.cache.size() >= kGemmPlanMaxCacheEntries) {
      state.cache.clear();
    }
    state.cache[key] = ok ? best_plan : GemmPlan{GemmPlan::Mode::kDirect, 1};
    return ok;
  }

  void *workspace = nullptr;
  if (cached_plan.mode == GemmPlan::Mode::kSplitK) {
    impl->MallocAsync(&workspace,
                      slice_bytes * static_cast<size_t>(cached_plan.splits),
                      stream);
  }
  const bool ok =
      RunGemmPlan(blas_handle, cuda_stream, trans_a, trans_b, type_a, type_b,
                  type_c, p, cached_plan, static_cast<float *>(workspace));
  if (workspace != nullptr) {
    impl->FreeAsync(workspace, stream);
  }
  if (!ok) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.cache[key] = {GemmPlan::Mode::kDirect, 1};
  }
  return ok;
}

}  // namespace

void Gemm(Device device, GemmParams p) {
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetBlasHandle(device))
          ->cublas_handle();

  if (p.batch_count == 1) {
    // strides are unused in the non-batched path; assert they are left at 0
    // to catch accidental misuse early.
    DCHECK_EQ(p.stride_a, 0LL);
    DCHECK_EQ(p.stride_b, 0LL);
    DCHECK_EQ(p.stride_c, 0LL);
  }

  const cublasOperation_t trans_a = ToCublasOperation(p.trans_a);
  const cublasOperation_t trans_b = ToCublasOperation(p.trans_b);
  const cudaDataType_t type_a = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_b = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_c = ToCudaDataType(p.output_dtype);
  // Always use CUBLAS_COMPUTE_32F: required for bf16/fp16 correctness,
  // and fine for fp32 (same compute path).
  const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;

  if (p.batch_count == 1) {
    if (TryOptimizedGemm(device, blas_handle, trans_a, trans_b, type_a, type_b,
                         type_c, p)) {
      return;
    }
    CUBLAS_CHECK(cublasGemmEx(blas_handle, trans_a, trans_b, p.m, p.n, p.k,
                              &p.alpha, p.A, type_a, p.lda, p.B, type_b, p.ldb,
                              &p.beta, p.C, type_c, p.ldc, compute_type,
                              CUBLAS_GEMM_DEFAULT));
  } else {
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        blas_handle, trans_a, trans_b, p.m, p.n, p.k, &p.alpha, p.A, type_a,
        p.lda, p.stride_a, p.B, type_b, p.ldb, p.stride_b, &p.beta, p.C, type_c,
        p.ldc, p.stride_c, p.batch_count, compute_type, CUBLAS_GEMM_DEFAULT));
  }
}

namespace {

struct LtBiasCacheKey {
  int device_index = 0;
  int trans_a = 0;
  int trans_b = 0;
  int input_dtype = 0;
  int output_dtype = 0;
  int bias_dtype = 0;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;

  bool operator==(const LtBiasCacheKey &o) const = default;
};

struct LtBiasCacheKeyHash {
  size_t operator()(const LtBiasCacheKey &k) const noexcept {
    size_t h = 0;
    auto mix = [&](size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<size_t>(k.device_index));
    mix(static_cast<size_t>(k.trans_a));
    mix(static_cast<size_t>(k.trans_b));
    mix(static_cast<size_t>(k.input_dtype));
    mix(static_cast<size_t>(k.output_dtype));
    mix(static_cast<size_t>(k.bias_dtype));
    mix(static_cast<size_t>(k.m));
    mix(static_cast<size_t>(k.n));
    mix(static_cast<size_t>(k.k));
    mix(static_cast<size_t>(k.lda));
    mix(static_cast<size_t>(k.ldb));
    mix(static_cast<size_t>(k.ldc));
    return h;
  }
};

struct LtBiasCacheEntry {
  bool supported = false;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
};

struct LtState {
  std::mutex mutex;
  std::unordered_map<int, cublasLtHandle_t> handles;
  std::unordered_map<LtBiasCacheKey, LtBiasCacheEntry, LtBiasCacheKeyHash>
      algo_cache;
};

// Intentionally leaked like CudaBlasHandle so global teardown never invokes
// cublasLtDestroy after CUDA runtime shutdown.
LtState &GetLtState() {
  static LtState *state = new LtState();
  return *state;
}

cublasLtHandle_t GetCublasLtHandle(const Device &device) {
  const int dev_idx = static_cast<int>(device.index());
  auto &state = GetLtState();
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.handles.find(dev_idx);
    if (it != state.handles.end()) {
      return it->second;
    }
  }
  infini_train::core::DeviceGuard guard(device);
  cublasLtHandle_t handle = nullptr;
  if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(state.mutex);
  auto [it, inserted] = state.handles.emplace(dev_idx, handle);
  if (!inserted) {
    cublasLtDestroy(handle);
  }
  return it->second;
}

}  // namespace

bool TryCublasLtGemmBias(const Device &device, const GemmParams &p,
                         const void *bias, DataType bias_dtype) {
  if (p.batch_count != 1 || p.beta != 0.0f || bias == nullptr || p.m <= 0 ||
      p.n <= 0 || p.k <= 0) {
    return false;
  }
  cublasLtHandle_t lt_handle = GetCublasLtHandle(device);
  if (lt_handle == nullptr) {
    return false;
  }

  const cublasOperation_t trans_a = ToCublasOperation(p.trans_a);
  const cublasOperation_t trans_b = ToCublasOperation(p.trans_b);
  const cudaDataType_t type_a = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_b = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_c = ToCudaDataType(p.output_dtype);
  const cudaDataType_t type_bias = ToCudaDataType(bias_dtype);

  const uint64_t rows_a =
      static_cast<uint64_t>(trans_a == CUBLAS_OP_N ? p.m : p.k);
  const uint64_t cols_a =
      static_cast<uint64_t>(trans_a == CUBLAS_OP_N ? p.k : p.m);
  const uint64_t rows_b =
      static_cast<uint64_t>(trans_b == CUBLAS_OP_N ? p.k : p.n);
  const uint64_t cols_b =
      static_cast<uint64_t>(trans_b == CUBLAS_OP_N ? p.n : p.k);

  cublasLtMatmulDesc_t matmul_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  auto cleanup = [&]() {
    if (c_desc) {
      cublasLtMatrixLayoutDestroy(c_desc);
    }
    if (b_desc) {
      cublasLtMatrixLayoutDestroy(b_desc);
    }
    if (a_desc) {
      cublasLtMatrixLayoutDestroy(a_desc);
    }
    if (matmul_desc) {
      cublasLtMatmulDescDestroy(matmul_desc);
    }
  };

  if (cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
  const void *bias_ptr = bias;
  if (cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                     &trans_a, sizeof(trans_a)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                     &trans_b, sizeof(trans_b)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                     &epilogue, sizeof(epilogue)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(
          matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr,
          sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(
          matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &type_bias,
          sizeof(type_bias)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&a_desc, type_a, rows_a, cols_a, p.lda) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&b_desc, type_b, rows_b, cols_b, p.ldb) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&c_desc, type_c, static_cast<uint64_t>(p.m),
                                 static_cast<uint64_t>(p.n),
                                 p.ldc) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }

  const LtBiasCacheKey key{
      .device_index = static_cast<int>(device.index()),
      .trans_a = static_cast<int>(trans_a),
      .trans_b = static_cast<int>(trans_b),
      .input_dtype = static_cast<int>(p.input_dtype),
      .output_dtype = static_cast<int>(p.output_dtype),
      .bias_dtype = static_cast<int>(bias_dtype),
      .m = p.m,
      .n = p.n,
      .k = p.k,
      .lda = p.lda,
      .ldb = p.ldb,
      .ldc = p.ldc,
  };

  auto &state = GetLtState();
  LtBiasCacheEntry entry{};
  bool cache_hit = false;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.algo_cache.find(key);
    if (it != state.algo_cache.end()) {
      entry = it->second;
      cache_hit = true;
    }
  }

  constexpr size_t kMaxWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
  constexpr size_t kMaxCacheEntries = 4096;
  if (!cache_hit) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      const size_t max_ws = kMaxWorkspaceBytes;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
          sizeof(max_ws));
      cublasLtMatmulHeuristicResult_t heuristic{};
      int returned = 0;
      if (cublasLtMatmulAlgoGetHeuristic(lt_handle, matmul_desc, a_desc, b_desc,
                                         c_desc, c_desc, pref, 1, &heuristic,
                                         &returned) == CUBLAS_STATUS_SUCCESS &&
          returned > 0 && heuristic.state == CUBLAS_STATUS_SUCCESS &&
          heuristic.workspaceSize <= kMaxWorkspaceBytes) {
        entry.supported = true;
        entry.algo = heuristic.algo;
        entry.workspace_size = heuristic.workspaceSize;
      }
      cublasLtMatmulPreferenceDestroy(pref);
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.algo_cache.size() >= kMaxCacheEntries) {
      state.algo_cache.clear();
    }
    state.algo_cache[key] = entry;
  }

  if (!entry.supported) {
    cleanup();
    return false;
  }

  auto *impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  const cudaStream_t cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(stream)
          ->cuda_stream();

  void *workspace = nullptr;
  if (entry.workspace_size > 0) {
    impl->MallocAsync(&workspace, entry.workspace_size, stream);
  }

  const float alpha = p.alpha;
  const float beta = 0.0f;
  const cublasStatus_t status =
      cublasLtMatmul(lt_handle, matmul_desc, &alpha, p.A, a_desc, p.B, b_desc,
                     &beta, p.C, c_desc, p.C, c_desc, &entry.algo, workspace,
                     entry.workspace_size, cuda_stream);

  if (workspace != nullptr) {
    impl->FreeAsync(workspace, stream);
  }
  cleanup();

  if (status != CUBLAS_STATUS_SUCCESS) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.algo_cache[key].supported = false;
    return false;
  }
  return true;
}

void SgemvCuda(const Device &device, const SgemvParams &p) {
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetBlasHandle(device))
          ->cublas_handle();
  CUBLAS_CHECK(cublasSgemv(blas_handle, ToCublasOperation(p.trans), p.m, p.n,
                           &p.alpha, p.A, p.lda, p.x, p.incx, &p.beta, p.y,
                           p.incy));
}

namespace {

struct BatchedPtrMeta {
  int batch_ndim = 0;
  int64_t batch_dims[kMaxGemmBatchDims] = {};
  int64_t strides_a[kMaxGemmBatchDims] = {};
  int64_t strides_b[kMaxGemmBatchDims] = {};
  int64_t strides_c[kMaxGemmBatchDims] = {};
};

__global__ void FillBatchedPtrsKernel(const uint8_t *base_a,
                                      const uint8_t *base_b, uint8_t *base_c,
                                      size_t elem_size_a, size_t elem_size_b,
                                      size_t elem_size_c, const void **ptrs_a,
                                      const void **ptrs_b, void **ptrs_c,
                                      int batch_count, BatchedPtrMeta meta) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch_count) {
    return;
  }
  int64_t rem = b;
  int64_t off_a = 0;
  int64_t off_b = 0;
  int64_t off_c = 0;
  for (int d = meta.batch_ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.batch_dims[d];
    rem /= meta.batch_dims[d];
    off_a += coord * meta.strides_a[d];
    off_b += coord * meta.strides_b[d];
    off_c += coord * meta.strides_c[d];
  }
  ptrs_a[b] = base_a + off_a * static_cast<int64_t>(elem_size_a);
  ptrs_b[b] = base_b + off_b * static_cast<int64_t>(elem_size_b);
  ptrs_c[b] = base_c + off_c * static_cast<int64_t>(elem_size_c);
}

}  // namespace

void GemmBatchedCuda(const Device &device, const GemmBatchedParams &p) {
  CHECK_GT(p.batch_count, 0);
  CHECK_GT(p.batch_ndim, 0);
  CHECK_LE(p.batch_ndim, kMaxGemmBatchDims);

  auto *impl = infini_train::core::GetDeviceGuardImpl(device.type());
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          impl->GetBlasHandle(device))
          ->cublas_handle();
  const cudaStream_t cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          impl->GetStream(device))
          ->cuda_stream();

  const size_t ptr_array_bytes =
      static_cast<size_t>(p.batch_count) * sizeof(void *);
  void *ptr_buf = nullptr;
  impl->MallocAsync(&ptr_buf, 3 * ptr_array_bytes, impl->GetStream(device));

  auto *ptrs_a = reinterpret_cast<const void **>(ptr_buf);
  auto *ptrs_b = reinterpret_cast<const void **>(
      reinterpret_cast<uint8_t *>(ptr_buf) + ptr_array_bytes);
  auto *ptrs_c = reinterpret_cast<void **>(
      reinterpret_cast<uint8_t *>(ptr_buf) + 2 * ptr_array_bytes);

  BatchedPtrMeta meta{};
  meta.batch_ndim = p.batch_ndim;
  for (int d = 0; d < p.batch_ndim; ++d) {
    meta.batch_dims[d] = p.batch_dims[d];
    meta.strides_a[d] = p.batch_strides_a[d];
    meta.strides_b[d] = p.batch_strides_b[d];
    meta.strides_c[d] = p.batch_strides_c[d];
  }

  const size_t in_elem_size = kDataTypeToSize.at(p.input_dtype);
  const size_t out_elem_size = kDataTypeToSize.at(p.output_dtype);

  constexpr int kThreads = 256;
  const int blocks = (p.batch_count + kThreads - 1) / kThreads;
  FillBatchedPtrsKernel<<<blocks, kThreads, 0, cuda_stream>>>(
      static_cast<const uint8_t *>(p.A), static_cast<const uint8_t *>(p.B),
      static_cast<uint8_t *>(p.C), in_elem_size, in_elem_size, out_elem_size,
      ptrs_a, ptrs_b, ptrs_c, p.batch_count, meta);

  const cublasOperation_t trans_a = ToCublasOperation(p.trans_a);
  const cublasOperation_t trans_b = ToCublasOperation(p.trans_b);
  const cudaDataType_t type_a = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_b = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_c = ToCudaDataType(p.output_dtype);

  CUBLAS_CHECK(cublasGemmBatchedEx(
      blas_handle, trans_a, trans_b, p.m, p.n, p.k, &p.alpha, ptrs_a, type_a,
      p.lda, ptrs_b, type_b, p.ldb, &p.beta, ptrs_c, type_c, p.ldc,
      p.batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

  impl->FreeAsync(ptr_buf, impl->GetStream(device));
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Gemm,
                infini_train::kernels::cuda::Gemm)
