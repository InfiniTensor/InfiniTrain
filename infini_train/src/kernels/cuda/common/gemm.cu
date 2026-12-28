#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"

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

bool UseCublasLt() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_USE_CUBLASLT");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtAutotune() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_TUNE");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtAdaptiveTune() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_ADAPTIVE");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtSplitK() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_SPLITK");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtTuneBeta() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_TUNE_BETA");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtFp32Opt() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_FP32_OPT");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

bool UseCublasLtV19Prune() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_V19_PRUNE");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool UseCublasLtSwizzle(bool is_pure_fp32) {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_SWIZZLE");
    if (env != nullptr) {
      return (env[0] != '0') ? 1 : 0;
    }
    return -1;
  }();
  return (mode >= 0) ? (mode != 0) : (is_pure_fp32 && UseCublasLtFp32Opt());
}

bool UseCublasLtSplitKExt(bool is_pure_fp32) {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_SPLITK_EXT");
    if (env != nullptr) {
      return (env[0] != '0') ? 1 : 0;
    }
    return -1;
  }();
  return (mode >= 0) ? (mode != 0) : (is_pure_fp32 && UseCublasLtFp32Opt());
}

bool UseCublasLtSplitKInplace(bool is_pure_fp32) {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_SPLITK_INPLACE");
    if (env != nullptr) {
      return (env[0] != '0') ? 1 : 0;
    }
    return -1;
  }();
  return (mode >= 0) ? (mode != 0) : (is_pure_fp32 && UseCublasLtFp32Opt());
}

bool UseCublasLtV18() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUBLASLT_V18");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

struct LtPlanKey {
  int32_t device_idx;
  int32_t trans_a;
  int32_t trans_b;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t lda;
  int32_t ldb;
  int32_t ldc;
  int32_t batch_count;
  int64_t stride_a;
  int64_t stride_b;
  int64_t stride_c;
  int32_t type_a;
  int32_t type_c;
  int32_t compute_type;

  bool operator==(const LtPlanKey &o) const {
    return device_idx == o.device_idx && trans_a == o.trans_a &&
           trans_b == o.trans_b && m == o.m && n == o.n && k == o.k &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
           batch_count == o.batch_count && stride_a == o.stride_a &&
           stride_b == o.stride_b && stride_c == o.stride_c &&
           type_a == o.type_a && type_c == o.type_c &&
           compute_type == o.compute_type;
  }
};

struct LtPlanKeyHash {
  size_t operator()(const LtPlanKey &k) const {
    auto mix = [](size_t h, size_t v) {
      return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    };
    size_t h = 0;
    h = mix(h, static_cast<size_t>(k.device_idx));
    h = mix(h, static_cast<size_t>((k.trans_a << 1) | k.trans_b));
    h = mix(h, static_cast<size_t>(k.m));
    h = mix(h, static_cast<size_t>(k.n));
    h = mix(h, static_cast<size_t>(k.k));
    h = mix(h, static_cast<size_t>(k.lda));
    h = mix(h, static_cast<size_t>(k.ldb));
    h = mix(h, static_cast<size_t>(k.ldc));
    h = mix(h, static_cast<size_t>(k.batch_count));
    h = mix(h, static_cast<size_t>(k.stride_a));
    h = mix(h, static_cast<size_t>(k.stride_b));
    h = mix(h, static_cast<size_t>(k.stride_c));
    h = mix(h, static_cast<size_t>(k.type_a));
    h = mix(h, static_cast<size_t>(k.type_c));
    h = mix(h, static_cast<size_t>(k.compute_type));
    return h;
  }
};

struct CachedLtPlan {
  bool valid = false;
  cublasLtMatmulDesc_t matmul_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
};

void DestroyLtPlan(CachedLtPlan *plan) {
  if (plan->matmul_desc) {
    cublasLtMatmulDescDestroy(plan->matmul_desc);
    plan->matmul_desc = nullptr;
  }
  if (plan->a_desc) {
    cublasLtMatrixLayoutDestroy(plan->a_desc);
    plan->a_desc = nullptr;
  }
  if (plan->b_desc) {
    cublasLtMatrixLayoutDestroy(plan->b_desc);
    plan->b_desc = nullptr;
  }
  if (plan->c_desc) {
    cublasLtMatrixLayoutDestroy(plan->c_desc);
    plan->c_desc = nullptr;
  }
  plan->valid = false;
}

bool TryRunCublasLt(const infini_train::core::cuda::CudaBlasHandle *blas,
                    int32_t device_idx, const GemmParams &p,
                    cublasOperation_t trans_a, cublasOperation_t trans_b,
                    cudaDataType_t type_a, cudaDataType_t type_b,
                    cudaDataType_t type_c, cublasComputeType_t compute_type) {
  if (!UseCublasLt() || blas->cublaslt_handle() == nullptr || p.m <= 0 ||
      p.n <= 0 || p.k <= 0 || p.batch_count <= 0) {
    return false;
  }
  if (((reinterpret_cast<uintptr_t>(p.A) | reinterpret_cast<uintptr_t>(p.B) |
        reinterpret_cast<uintptr_t>(p.C)) &
       15ULL) != 0ULL) {
    return false;
  }

  const LtPlanKey key{
      .device_idx = device_idx,
      .trans_a = static_cast<int32_t>(trans_a),
      .trans_b = static_cast<int32_t>(trans_b),
      .m = p.m,
      .n = p.n,
      .k = p.k,
      .lda = p.lda,
      .ldb = p.ldb,
      .ldc = p.ldc,
      .batch_count = p.batch_count,
      .stride_a = p.stride_a,
      .stride_b = p.stride_b,
      .stride_c = p.stride_c,
      .type_a = static_cast<int32_t>(type_a),
      .type_c = static_cast<int32_t>(type_c),
      .compute_type = static_cast<int32_t>(compute_type),
  };

  static thread_local std::unordered_map<LtPlanKey, CachedLtPlan, LtPlanKeyHash>
      plan_cache;
  auto it = plan_cache.find(key);
  if (it == plan_cache.end()) {
    CachedLtPlan plan;
    const uint64_t rows_a = (trans_a == CUBLAS_OP_N)
                                ? static_cast<uint64_t>(p.m)
                                : static_cast<uint64_t>(p.k);
    const uint64_t cols_a = (trans_a == CUBLAS_OP_N)
                                ? static_cast<uint64_t>(p.k)
                                : static_cast<uint64_t>(p.m);
    const uint64_t rows_b = (trans_b == CUBLAS_OP_N)
                                ? static_cast<uint64_t>(p.k)
                                : static_cast<uint64_t>(p.n);
    const uint64_t cols_b = (trans_b == CUBLAS_OP_N)
                                ? static_cast<uint64_t>(p.n)
                                : static_cast<uint64_t>(p.k);

    bool ok = (cublasLtMatmulDescCreate(&plan.matmul_desc, compute_type,
                                        CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatmulDescSetAttribute(
                   plan.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                   sizeof(trans_a)) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatmulDescSetAttribute(
                   plan.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                   sizeof(trans_b)) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatrixLayoutCreate(&plan.a_desc, type_a, rows_a, cols_a,
                                          p.lda) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatrixLayoutCreate(&plan.b_desc, type_b, rows_b, cols_b,
                                          p.ldb) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatrixLayoutCreate(&plan.c_desc, type_c, p.m, p.n,
                                          p.ldc) == CUBLAS_STATUS_SUCCESS);

    if (ok && p.batch_count > 1) {
      const int32_t bc = p.batch_count;
      const int64_t sa = p.stride_a;
      const int64_t sb = p.stride_b;
      const int64_t sc = p.stride_c;
      ok = (cublasLtMatrixLayoutSetAttribute(
                plan.a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
           (cublasLtMatrixLayoutSetAttribute(
                plan.a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa,
                sizeof(sa)) == CUBLAS_STATUS_SUCCESS) &&
           (cublasLtMatrixLayoutSetAttribute(
                plan.b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
           (cublasLtMatrixLayoutSetAttribute(
                plan.b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb,
                sizeof(sb)) == CUBLAS_STATUS_SUCCESS) &&
           (cublasLtMatrixLayoutSetAttribute(
                plan.c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
           (cublasLtMatrixLayoutSetAttribute(
                plan.c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc,
                sizeof(sc)) == CUBLAS_STATUS_SUCCESS);
    }

    if (ok) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        const size_t ws_bytes = blas->workspace_size();
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
            sizeof(ws_bytes));
        constexpr int kMaxCap = 32;
        static const int kMaxResults = []() {
          const char *env = std::getenv("INFINITRAIN_CUBLASLT_MAX_RESULTS");
          if (env != nullptr) {
            const int v = static_cast<int>(std::strtol(env, nullptr, 10));
            if (v >= 1 && v <= kMaxCap) {
              return v;
            }
          }
          return UseCublasLtV18() ? 24 : 16;
        }();
        cublasLtMatmulHeuristicResult_t results[kMaxCap];
        int returned = 0;
        const cublasStatus_t h_status = cublasLtMatmulAlgoGetHeuristic(
            blas->cublaslt_handle(), plan.matmul_desc, plan.a_desc, plan.b_desc,
            plan.c_desc, plan.c_desc, pref, kMaxResults, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (h_status == CUBLAS_STATUS_SUCCESS && returned > 0) {
          cublasLtMatmulAlgo_t best_algo = results[0].algo;
          const int64_t total_macs = static_cast<int64_t>(p.m) * p.n * p.k *
                                     static_cast<int64_t>(p.batch_count);
          cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
          const bool is_capturing =
              (cudaStreamIsCapturing(blas->cuda_stream(), &cap_status) ==
                   cudaSuccess &&
               cap_status != cudaStreamCaptureStatusNone);
          const bool need_beta_scratch = (p.beta != 0.0f);
          const bool can_tune_beta =
              !need_beta_scratch || (UseCublasLtTuneBeta() && p.ldc >= p.m &&
                                     (p.batch_count == 1 || p.stride_c >= 0));
          if (!is_capturing && UseCublasLtAutotune() && can_tune_beta &&
              (need_beta_scratch || (p.C != p.A && p.C != p.B)) &&
              total_macs >= 1000000LL) {
            void *tune_c = p.C;
            void *tune_c_alloc = nullptr;
            const cudaStream_t stream = blas->cuda_stream();
            bool scratch_ok = true;
            if (need_beta_scratch) {
              const size_t elem_bytes = (type_c == CUDA_R_32F) ? 4ULL : 2ULL;
              const uint64_t matrix_elems =
                  static_cast<uint64_t>(p.ldc) * static_cast<uint64_t>(p.n);
              const uint64_t total_elems =
                  (p.batch_count > 1)
                      ? (static_cast<uint64_t>(p.batch_count - 1) *
                             static_cast<uint64_t>(p.stride_c) +
                         matrix_elems)
                      : matrix_elems;
              const size_t c_bytes =
                  static_cast<size_t>(total_elems) * elem_bytes;
              if (c_bytes == 0 || c_bytes > (128ULL << 20) ||
                  cudaMalloc(&tune_c_alloc, c_bytes) != cudaSuccess) {
                cudaGetLastError();
                scratch_ok = false;
              } else {
                cudaMemsetAsync(tune_c_alloc, 0, c_bytes, stream);
                tune_c = tune_c_alloc;
              }
            }
            cudaEvent_t ev_start = nullptr;
            cudaEvent_t ev_stop = nullptr;
            if (scratch_ok && cudaEventCreate(&ev_start) == cudaSuccess &&
                cudaEventCreate(&ev_stop) == cudaSuccess) {
              float best_ms = std::numeric_limits<float>::max();
              const bool adaptive = UseCublasLtAdaptiveTune();
              const bool v18_tune = UseCublasLtV18();
              const bool v19_prune = UseCublasLtV19Prune();
              bool first_cand = true;
              auto bench_algo = [&](const cublasLtMatmulAlgo_t &cand) -> float {
                // Warmup call (also loads cubin under
                // CUDA_MODULE_LOADING=LAZY); extra warmup on first candidate
                // stabilizes boost clock before timing.
                const int warmups = (v18_tune && first_cand) ? 2 : 1;
                for (int w = 0; w < warmups; ++w) {
                  if (cublasLtMatmul(blas->cublaslt_handle(), plan.matmul_desc,
                                     &p.alpha, p.A, plan.a_desc, p.B,
                                     plan.b_desc, &p.beta, tune_c, plan.c_desc,
                                     tune_c, plan.c_desc, &cand,
                                     blas->workspace(), ws_bytes,
                                     stream) != CUBLAS_STATUS_SUCCESS) {
                    return std::numeric_limits<float>::max();
                  }
                }
                first_cand = false;
                int reps = 2;
                float probe_ms = std::numeric_limits<float>::max();
                if (adaptive) {
                  cudaEventRecord(ev_start, stream);
                  if (cublasLtMatmul(blas->cublaslt_handle(), plan.matmul_desc,
                                     &p.alpha, p.A, plan.a_desc, p.B,
                                     plan.b_desc, &p.beta, tune_c, plan.c_desc,
                                     tune_c, plan.c_desc, &cand,
                                     blas->workspace(), ws_bytes,
                                     stream) != CUBLAS_STATUS_SUCCESS) {
                    return std::numeric_limits<float>::max();
                  }
                  cudaEventRecord(ev_stop, stream);
                  if (cudaEventSynchronize(ev_stop) != cudaSuccess ||
                      cudaEventElapsedTime(&probe_ms, ev_start, ev_stop) !=
                          cudaSuccess) {
                    return std::numeric_limits<float>::max();
                  }
                  const float reject_mult =
                      v18_tune ? (v19_prune ? 1.6f : 3.0f) : 2.5f;
                  if (best_ms < std::numeric_limits<float>::max() &&
                      probe_ms > best_ms * reject_mult) {
                    return probe_ms;
                  }
                  if (!v18_tune && probe_ms >= 0.25f) {
                    if (probe_ms < best_ms) {
                      best_ms = probe_ms;
                      best_algo = cand;
                    }
                    return probe_ms;
                  }
                  reps = (probe_ms < 0.05f) ? 6 : (probe_ms < 0.25f ? 3 : 2);
                }
                const int bursts = v18_tune ? 2 : 1;
                float min_avg_ms = probe_ms;
                for (int b = 0; b < bursts; ++b) {
                  cudaEventRecord(ev_start, stream);
                  bool rep_ok = true;
                  for (int r = 0; r < reps; ++r) {
                    if (cublasLtMatmul(blas->cublaslt_handle(),
                                       plan.matmul_desc, &p.alpha, p.A,
                                       plan.a_desc, p.B, plan.b_desc, &p.beta,
                                       tune_c, plan.c_desc, tune_c, plan.c_desc,
                                       &cand, blas->workspace(), ws_bytes,
                                       stream) != CUBLAS_STATUS_SUCCESS) {
                      rep_ok = false;
                      break;
                    }
                  }
                  cudaEventRecord(ev_stop, stream);
                  if (rep_ok && cudaEventSynchronize(ev_stop) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev_start, ev_stop) ==
                        cudaSuccess) {
                      const float avg_ms = ms / static_cast<float>(reps);
                      if (avg_ms < min_avg_ms) {
                        min_avg_ms = avg_ms;
                      }
                    }
                  }
                  if (v19_prune && b == 0 &&
                      best_ms < std::numeric_limits<float>::max() &&
                      min_avg_ms > best_ms * 1.15f) {
                    break;
                  }
                }
                if (min_avg_ms < best_ms) {
                  best_ms = min_avg_ms;
                  best_algo = cand;
                }
                return min_avg_ms;
              };
              float base_ms[kMaxCap];
              int order[kMaxCap];
              int num_valid = 0;
              for (int i = 0; i < returned; ++i) {
                base_ms[i] = std::numeric_limits<float>::max();
                if (results[i].state != CUBLAS_STATUS_SUCCESS) {
                  continue;
                }
                base_ms[i] = bench_algo(results[i].algo);
                order[num_valid++] = i;
              }
              if (v18_tune && num_valid > 1) {
                std::sort(order, order + num_valid, [&](int a, int b) {
                  return base_ms[a] < base_ms[b];
                });
              }
              const bool is_pure_fp32 =
                  (type_a == CUDA_R_32F && type_c == CUDA_R_32F);
              auto try_swizzle = [&](const cublasLtMatmulAlgo_t &base_algo) {
                uint32_t sw_cap = 0;
                size_t ret_sz = 0;
                if (cublasLtMatmulAlgoCapGetAttribute(
                        &base_algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,
                        &sw_cap, sizeof(sw_cap),
                        &ret_sz) != CUBLAS_STATUS_SUCCESS ||
                    sw_cap == 0U) {
                  return;
                }
                uint32_t cur_sw = 0;
                cublasLtMatmulAlgoConfigGetAttribute(
                    &base_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cur_sw,
                    sizeof(cur_sw), &ret_sz);
                const uint32_t alt_sw = (cur_sw == 0U) ? 1U : 0U;
                cublasLtMatmulAlgo_t cand = base_algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoConfigSetAttribute(
                        &cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &alt_sw,
                        sizeof(alt_sw)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulAlgoCheck(
                        blas->cublaslt_handle(), plan.matmul_desc, plan.a_desc,
                        plan.b_desc, plan.c_desc, plan.c_desc, &cand,
                        &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize <= ws_bytes) {
                  bench_algo(cand);
                }
              };
              const bool use_swizzle = UseCublasLtSwizzle(is_pure_fp32);
              if (use_swizzle) {
                const int sw_n = std::min(num_valid, v18_tune ? 6 : 8);
                for (int k = 0; k < sw_n; ++k) {
                  try_swizzle(results[order[k]].algo);
                }
              }
              const int64_t est_tiles = static_cast<int64_t>(p.batch_count) *
                                        ((p.m + 63) / 64) * ((p.n + 63) / 64);
              const bool sk_ext = UseCublasLtSplitKExt(is_pure_fp32);
              const bool sk_inplace = UseCublasLtSplitKInplace(is_pure_fp32);
              const int64_t min_k = sk_ext ? 256 : 512;
              if (UseCublasLtSplitK() && p.k >= min_k && est_tiles < 512) {
                const int top_n = std::min(
                    num_valid, v18_tune ? (sk_ext ? 8 : 6)
                                        : (sk_ext ? 12 : (adaptive ? 8 : 6)));
                constexpr int kSplitsStd[] = {2, 4, 8, 16, 32};
                constexpr int kSplitsExt[] = {2, 3, 4, 6, 8, 12, 16, 32};
                const int *splits = sk_ext ? kSplitsExt : kSplitsStd;
                const int num_splits = sk_ext ? 8 : 5;
                for (int k = 0; k < top_n; ++k) {
                  const int i = order[k];
                  int32_t splitk_support = 0;
                  size_t ret_sz = 0;
                  if (cublasLtMatmulAlgoCapGetAttribute(
                          &results[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                          &splitk_support, sizeof(splitk_support),
                          &ret_sz) != CUBLAS_STATUS_SUCCESS ||
                      splitk_support == 0) {
                    continue;
                  }
                  uint32_t red_mask = 0;
                  if (cublasLtMatmulAlgoCapGetAttribute(
                          &results[i].algo,
                          CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &red_mask,
                          sizeof(red_mask), &ret_sz) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                  }
                  const uint32_t schemes[2] = {
                      CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
                      CUBLASLT_REDUCTION_SCHEME_INPLACE};
                  const int num_schemes = sk_inplace ? 2 : 1;
                  for (int si = 0; si < num_schemes; ++si) {
                    const uint32_t scheme = schemes[si];
                    if ((red_mask & scheme) == 0U) {
                      continue;
                    }
                    for (int ki = 0; ki < num_splits; ++ki) {
                      const int sk = splits[ki];
                      const int64_t sk_tile_cap = adaptive ? 128 : 32;
                      if (p.k < sk * 64 ||
                          (sk > 8 &&
                           (est_tiles > sk_tile_cap || p.k < sk * 128))) {
                        continue;
                      }
                      cublasLtMatmulAlgo_t cand = results[i].algo;
                      if (cublasLtMatmulAlgoConfigSetAttribute(
                              &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk,
                              sizeof(sk)) != CUBLAS_STATUS_SUCCESS ||
                          cublasLtMatmulAlgoConfigSetAttribute(
                              &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                              &scheme,
                              sizeof(scheme)) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                      }
                      cublasLtMatmulHeuristicResult_t chk{};
                      if (cublasLtMatmulAlgoCheck(blas->cublaslt_handle(),
                                                  plan.matmul_desc, plan.a_desc,
                                                  plan.b_desc, plan.c_desc,
                                                  plan.c_desc, &cand, &chk) ==
                              CUBLAS_STATUS_SUCCESS &&
                          chk.state == CUBLAS_STATUS_SUCCESS &&
                          chk.workspaceSize <= ws_bytes) {
                        bench_algo(cand);
                      }
                    }
                  }
                }
                // Combined SWIZZLE + SPLITK probe on the winning Split-K algo
                if (v18_tune && use_swizzle) {
                  int32_t win_sk = 1;
                  size_t ret_sz = 0;
                  if (cublasLtMatmulAlgoConfigGetAttribute(
                          &best_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &win_sk,
                          sizeof(win_sk), &ret_sz) == CUBLAS_STATUS_SUCCESS &&
                      win_sk > 1) {
                    try_swizzle(best_algo);
                  }
                }
              }
            }
            if (ev_start) {
              cudaEventDestroy(ev_start);
            }
            if (ev_stop) {
              cudaEventDestroy(ev_stop);
            }
            if (tune_c_alloc != nullptr) {
              cudaStreamSynchronize(stream);
              cudaFree(tune_c_alloc);
            }
          }
          plan.algo = best_algo;
          plan.valid = true;
        }
      }
    }
    if (!plan.valid) {
      DestroyLtPlan(&plan);
    }
    it = plan_cache.emplace(key, plan).first;
  }

  CachedLtPlan &plan = it->second;
  if (!plan.valid) {
    return false;
  }
  const cublasStatus_t status = cublasLtMatmul(
      blas->cublaslt_handle(), plan.matmul_desc, &p.alpha, p.A, plan.a_desc,
      p.B, plan.b_desc, &p.beta, p.C, plan.c_desc, p.C, plan.c_desc, &plan.algo,
      blas->workspace(), blas->workspace_size(), blas->cuda_stream());
  if (status != CUBLAS_STATUS_SUCCESS) {
    DestroyLtPlan(&plan);
    return false;
  }
  return true;
}

}  // namespace

void Gemm(Device device, GemmParams p) {
  auto *blas_wrapper = dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
      infini_train::core::GetDeviceGuardImpl(device.type())
          ->GetBlasHandle(device));
  const cublasHandle_t blas_handle = blas_wrapper->cublas_handle();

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
  // Default to strict IEEE FP32 (CUBLAS_COMPUTE_32F) for FP32 precision
  // alignment; opt-in INFINITRAIN_ALLOW_TF32=1 enables Tensor Core TF32 on FP32
  // inputs (analogous to torch.backends.cuda.matmul.allow_tf32).
  static const bool allow_tf32 = []() {
    const char *env = std::getenv("INFINITRAIN_ALLOW_TF32");
    return env != nullptr &&
           (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
  }();
  const cublasComputeType_t compute_type =
      (allow_tf32 && p.input_dtype == DataType::kFLOAT32 &&
       p.output_dtype == DataType::kFLOAT32)
          ? CUBLAS_COMPUTE_32F_FAST_TF32
          : CUBLAS_COMPUTE_32F;

  if (TryRunCublasLt(blas_wrapper, static_cast<int32_t>(device.index()), p,
                     trans_a, trans_b, type_a, type_b, type_c, compute_type)) {
    return;
  }

  if (p.batch_count == 1) {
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

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Gemm,
                infini_train::kernels::cuda::Gemm)
