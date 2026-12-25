#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cstdint>
#include <cstdlib>

#include <cublas_v2.h>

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

#if CUBLAS_VERSION == 120803
// Measured on SM 12.0 with cuBLASLt 12.8.3. These choices only apply to
// packed, column-major BF16 inputs with alpha=1. Only dW may accumulate.
// Vocabulary dX uses the reference three-way FP32 reduction on SM 12.0.
struct LtChoice {
  int m, n, k;
  cublasOperation_t trans_a, trans_b;
  int tile, stages, swizzle;
  int split = 1;
};

constexpr LtChoice kChoices[] = {
    // dW (FP32 output).
    {2048, 16384, 5120, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_128x128,
     CUBLASLT_MATMUL_STAGES_32x5, 0},
    {8192, 2048, 5120, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x128,
     CUBLASLT_MATMUL_STAGES_32x6, 1},
    {2048, 3072, 5120, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x128,
     CUBLASLT_MATMUL_STAGES_32x6, 0},
    {2048, 2048, 5120, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 0},
    {2048, 16384, 1280, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_128x128,
     CUBLASLT_MATMUL_STAGES_32x4, 1},
    {8192, 2048, 1280, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 1},
    {2048, 3072, 1280, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 0},
    {2048, 2048, 1280, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 0},
    {2048, 16384, 640, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_128x128,
     CUBLASLT_MATMUL_STAGES_32x4, 0},
    {8192, 2048, 640, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 1},
    {2048, 3072, 640, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 0},
    {2048, 2048, 640, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x6, 1},
    // dX (FP32 output).
    {2048, 5120, 128256, CUBLAS_OP_N, CUBLAS_OP_N, CUBLASLT_MATMUL_TILE_256x128,
     CUBLASLT_MATMUL_STAGES_32x3, 1, 3},
    {2048, 5120, 16384, CUBLAS_OP_N, CUBLAS_OP_N, CUBLASLT_MATMUL_TILE_256x128,
     CUBLASLT_MATMUL_STAGES_32x3, 0},
    // Forward (BF16 output).
    {16384, 5120, 2048, CUBLAS_OP_T, CUBLAS_OP_N, CUBLASLT_MATMUL_TILE_128x128,
     CUBLASLT_MATMUL_STAGES_64x3, 0},
    {3072, 1280, 2048, CUBLAS_OP_T, CUBLAS_OP_N, CUBLASLT_MATMUL_TILE_128x64,
     CUBLASLT_MATMUL_STAGES_64x3, 0},
    {3072, 640, 2048, CUBLAS_OP_T, CUBLAS_OP_N, CUBLASLT_MATMUL_TILE_64x64,
     CUBLASLT_MATMUL_STAGES_32x10, 0},
};

struct LtContext {
  cublasLtHandle_t handle = nullptr;
  int index = -1;

  LtContext() {
    const char *flag = std::getenv("INFINITRAIN_CUDA_TUNED_GEMM");
    if ((flag && flag[0] == '0') || cublasLtGetVersion() != CUBLAS_VERSION)
      return;
    int major, minor;
    CUDA_CHECK(cudaGetDevice(&index));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      index));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                      index));
    if (major == 12 && minor == 0 &&
        cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS)
      handle = nullptr;
  }
  ~LtContext() {
    if (handle) cublasLtDestroy(handle);
  }
};

bool TryTunedGemm(const Device &device, cublasHandle_t blas,
                  const GemmParams &p, cublasOperation_t ta,
                  cublasOperation_t tb, cudaDataType_t out) {
  if (p.input_dtype != DataType::kBFLOAT16 || p.alpha != 1.0f ||
      (p.beta != 0.0f &&
       !(p.beta == 1.0f && ta == CUBLAS_OP_N && tb == CUBLAS_OP_T)) ||
      out != (ta == CUBLAS_OP_T ? CUDA_R_16BF : CUDA_R_32F) ||
      p.lda != (ta == CUBLAS_OP_T ? p.k : p.m) ||
      p.ldb != (tb == CUBLAS_OP_T ? p.n : p.k) || p.ldc != p.m)
    return false;

  constexpr uintptr_t kAlignment = 256;
  if ((reinterpret_cast<uintptr_t>(p.A) | reinterpret_cast<uintptr_t>(p.B) |
       reinterpret_cast<uintptr_t>(p.C)) %
      kAlignment)
    return false;

  for (auto choice : kChoices) {
    if (choice.m != p.m || choice.n != p.n || choice.k != p.k ||
        choice.trans_a != ta || choice.trans_b != tb)
      continue;

    // The beta=1 accumulator reads a full FP32 output before writing.
    // Its preferred tile may differ from the first microbatch's tile.
    static const bool retune = [] {
      const auto *flag = std::getenv("INFINITRAIN_BETA_RETUNE");
      return !flag || flag[0] != '0';
    }();
    if (retune && p.beta == 1.f) {
      if (p.m == 2048 && p.n == 16384 && p.k == 640) {
        choice.tile = CUBLASLT_MATMUL_TILE_64x64;
        choice.stages = CUBLASLT_MATMUL_STAGES_32x6;
        choice.swizzle = 0;
      }
    }
    if (choice.split > 1) {
      static const bool head_enabled = [] {
        const auto *flag = std::getenv("INFINITRAIN_HEAD_SPLIT");
        return !flag || flag[0] != '0';
      }();
      if (!head_enabled) return false;
    }
    thread_local LtContext ctx;
    if (!ctx.handle || ctx.index != device.index()) return false;

    // Stack descriptors avoid allocations. Always use the framework's active
    // stream, even if it changed between two uses of the same handle.
    cudaStream_t stream;
    CUBLAS_CHECK(cublasGetStream(blas, &stream));
    cublasLtMatrixLayoutOpaque_t a, b, c;
    cublasLtMatmulDescOpaque_t desc;
    CUBLAS_CHECK(cublasLtMatrixLayoutInit(
        &a, CUDA_R_16BF, p.lda, ta == CUBLAS_OP_T ? p.m : p.k, p.lda));
    CUBLAS_CHECK(cublasLtMatrixLayoutInit(
        &b, CUDA_R_16BF, p.ldb, tb == CUBLAS_OP_T ? p.k : p.n, p.ldb));
    CUBLAS_CHECK(cublasLtMatrixLayoutInit(&c, out, p.m, p.n, p.ldc));
    CUBLAS_CHECK(cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        &desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        &desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));

    constexpr int kAlgoId = 21;
    constexpr int kReduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulAlgo_t algo;
    cublasLtMatmulHeuristicResult_t check{};
    if (cublasLtMatmulAlgoInit(ctx.handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                               CUDA_R_16BF, CUDA_R_16BF, out, out, kAlgoId,
                               &algo) ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &choice.tile,
            sizeof(choice.tile)) ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &choice.stages,
            sizeof(choice.stages)) ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &choice.swizzle,
            sizeof(choice.swizzle)) ||
        (choice.split > 1 && (cublasLtMatmulAlgoConfigSetAttribute(
                                  &algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                  &choice.split, sizeof(choice.split)) ||
                              cublasLtMatmulAlgoConfigSetAttribute(
                                  &algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                  &kReduction, sizeof(kReduction)))) ||
        cublasLtMatmulAlgoCheck(ctx.handle, &desc, &a, &b, &c, &c, &algo,
                                &check) ||
        check.state ||
        check.workspaceSize != (choice.split > 1 ? 120u * 1024u * 1024u : 0u))
      return false;

    // Keep scratch lifetime local to this GEMM on the handle's actual stream.
    // Fall back before any output has been written if scratch is unavailable.
    void *workspace = nullptr;
    if (check.workspaceSize) {
      cudaStreamCaptureStatus capture;
      CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
      if (capture != cudaStreamCaptureStatusNone) return false;
      CUDA_CHECK(cudaPeekAtLastError());
      const auto allocation =
          cudaMallocAsync(&workspace, check.workspaceSize, stream);
      if (allocation == cudaErrorMemoryAllocation ||
          allocation == cudaErrorNotSupported) {
        const auto pending = cudaGetLastError();
        if (pending != allocation) CUDA_CHECK(pending);
        return false;
      }
      CUDA_CHECK(allocation);
    }
    const auto launch_status = cublasLtMatmul(
        ctx.handle, &desc, &p.alpha, p.A, &a, p.B, &b, &p.beta, p.C, &c, p.C,
        &c, &algo, workspace, check.workspaceSize, stream);
    if (workspace) CUDA_CHECK(cudaFreeAsync(workspace, stream));
    if (launch_status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
    CUBLAS_CHECK(launch_status);
    return true;
  }
  return false;
}
#endif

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
#if CUBLAS_VERSION == 120803
    if (TryTunedGemm(device, blas_handle, p, trans_a, trans_b, type_c)) return;
#endif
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
__global__ void BuildGemmPointers(const char *a, const char *b, char *c,
                                  const void **a_ptrs, const void **b_ptrs,
                                  void **c_ptrs, int count,
                                  GemmBatchShape shape, MatrixBatchStrides as,
                                  MatrixBatchStrides bs,
                                  MatrixBatchStrides cs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int64_t a_offset = 0, b_offset = 0, c_offset = 0;
  int64_t index = i;
  for (int axis = shape.rank - 1; axis >= 0; --axis) {
    const auto coord = index % shape.sizes[axis];
    index /= shape.sizes[axis];
    a_offset += coord * as.bytes[axis];
    b_offset += coord * bs.bytes[axis];
    c_offset += coord * cs.bytes[axis];
  }
  a_ptrs[i] = a + a_offset;
  b_ptrs[i] = b + b_offset;
  c_ptrs[i] = c + c_offset;
}
}  // namespace

void GemmPointerBatch(Device device, const GemmParams &p, GemmBatchShape shape,
                      MatrixBatchStrides as, MatrixBatchStrides bs,
                      MatrixBatchStrides cs) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const auto stream =
      static_cast<core::cuda::CudaStream *>(impl->GetStream(device))
          ->cuda_stream();
  const auto handle =
      static_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  void *scratch = nullptr;
  const auto count = p.batch_count;
  CUDA_CHECK(
      cudaMallocAsync(&scratch, 3 * size_t(count) * sizeof(void *), stream));
  auto **a_ptrs = static_cast<const void **>(scratch);
  auto **b_ptrs = a_ptrs + count;
  auto **c_ptrs = static_cast<void **>(scratch) + 2 * size_t(count);
  BuildGemmPointers<<<(count + 127) / 128, 128, 0, stream>>>(
      static_cast<const char *>(p.A), static_cast<const char *>(p.B),
      static_cast<char *>(p.C), a_ptrs, b_ptrs, c_ptrs, count, shape, as, bs,
      cs);
  const auto input_type = ToCudaDataType(p.input_dtype);
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, ToCublasOperation(p.trans_a), ToCublasOperation(p.trans_b), p.m,
      p.n, p.k, &p.alpha, a_ptrs, input_type, p.lda, b_ptrs, input_type, p.ldb,
      &p.beta, c_ptrs, ToCudaDataType(p.output_dtype), p.ldc, count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CUDA_CHECK(cudaFreeAsync(scratch, stream));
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
