#pragma once

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

/**
 * Execute the GEMM described by `p` via the CUDA backend.
 *
 * Arguments are passed by value to match Dispatcher function erasure reliably.
 */
void Gemm(Device device, GemmParams p);

// Attempts to execute C = alpha * op(A) * op(B) + bias (1D vector of length m
// added to every column of C, matching row-major output[j, i] += bias[i]) using
// cuBLASLt CUBLASLT_EPILOGUE_BIAS with beta=0. Returns false when unsupported
// so callers can fall back to bias copy + Gemm.
bool TryCublasLtGemmBias(const Device &device, const GemmParams &p,
                         const void *bias, DataType bias_dtype);

/**
 * Parameter bundle for a single SGEMV call (fp32 only):
 *   y = alpha * op(A) * x + beta * y
 *
 * op(A) is m_phys-by-n_phys when trans==N, or n_phys-by-m_phys when trans==T,
 * where m_phys and n_phys are the physical (pre-transpose) row/col counts of A.
 */
struct SgemvParams {
  GemmTranspose trans = GemmTranspose::kNoTranspose;
  int m = 0;
  int n = 0;
  const float *A = nullptr;
  int lda = 0;
  const float *x = nullptr;
  int incx = 1;
  float *y = nullptr;
  int incy = 1;
  float alpha = 1.0f;
  float beta = 0.0f;
};

void SgemvCuda(const Device &device, const SgemvParams &p);

// Maximum number of coalesced batch dimensions supported by GemmBatchedCuda.
constexpr int kMaxGemmBatchDims = 6;

// Parameter bundle for a pointer-array batched GEMM (cublasGemmBatchedEx)
// supporting non-uniform multi-dimensional batch strides without copying.
struct GemmBatchedParams {
  GemmTranspose trans_a = GemmTranspose::kNoTranspose;
  GemmTranspose trans_b = GemmTranspose::kNoTranspose;

  int m = 0;
  int n = 0;
  int k = 0;

  const void *A = nullptr;
  int lda = 0;
  const void *B = nullptr;
  int ldb = 0;
  void *C = nullptr;
  int ldc = 0;

  float alpha = 1.0f;
  float beta = 0.0f;

  int batch_count = 0;
  int batch_ndim = 0;
  int64_t batch_dims[kMaxGemmBatchDims] = {};
  int64_t batch_strides_a[kMaxGemmBatchDims] = {};
  int64_t batch_strides_b[kMaxGemmBatchDims] = {};
  int64_t batch_strides_c[kMaxGemmBatchDims] = {};

  DataType input_dtype = DataType::kFLOAT32;
  DataType output_dtype = DataType::kFLOAT32;
};

void GemmBatchedCuda(const Device &device, const GemmBatchedParams &p);

}  // namespace infini_train::kernels::cuda
