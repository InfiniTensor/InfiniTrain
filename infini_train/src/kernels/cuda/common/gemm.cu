#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cstdint>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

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

__global__ void BuildGemmPointers(GemmParams p, int count, int64_t outer_a,
                                  int64_t outer_b, int64_t outer_c,
                                  int in_bytes, int out_bytes, const void **lhs,
                                  const void **rhs, void **out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int outer = i / p.batch_count;
  const int inner = i % p.batch_count;
  const int64_t offset_a = outer * outer_a + inner * p.stride_a;
  const int64_t offset_b = outer * outer_b + inner * p.stride_b;
  const int64_t offset_c = outer * outer_c + inner * p.stride_c;
  lhs[i] = static_cast<const char *>(p.A) + offset_a * in_bytes;
  rhs[i] = static_cast<const char *>(p.B) + offset_b * in_bytes;
  out[i] = static_cast<char *>(p.C) + offset_c * out_bytes;
}

}  // namespace

// Each batch has its own base address. The inner dimension uses the
// existing strided GEMM plan. Output rows may interleave independent heads.
bool NestedBatchGemm(Device device, GemmParams p, int count, int64_t outer_a,
                     int64_t outer_b, int64_t outer_c) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const auto handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  cudaStream_t stream;
  CUBLAS_CHECK(cublasGetStream(handle, &stream));
  // Temporary storage is allocated and released on the framework stream.
  auto *active =
      dynamic_cast<core::cuda::CudaStream *>(impl->GetStream(device));
  if (!active || active->cuda_stream() != stream) {
    return false;
  }
  const int in_bytes = p.input_dtype == DataType::kFLOAT32 ? 4 : 2;
  const int out_bytes = p.output_dtype == DataType::kFLOAT32 ? 4 : 2;
  const auto bytes = sizeof(void *) * count;
  TensorBuffer workspace(device, 3 * bytes);
  auto *base = static_cast<char *>(workspace.DataPtr());
  auto **lhs = reinterpret_cast<const void **>(base);
  auto **rhs = reinterpret_cast<const void **>(base + bytes);
  auto **out = reinterpret_cast<void **>(base + 2 * bytes);
  BuildGemmPointers<<<(count + 127) / 128, 128, 0, stream>>>(
      p, count, outer_a, outer_b, outer_c, in_bytes, out_bytes, lhs, rhs, out);
  CUDA_CHECK(cudaGetLastError());
  const auto input = ToCudaDataType(p.input_dtype);
  const auto gemm_result = cublasGemmBatchedEx(
      handle, ToCublasOperation(p.trans_a), ToCublasOperation(p.trans_b), p.m,
      p.n, p.k, &p.alpha, lhs, input, p.lda, rhs, input, p.ldb, &p.beta, out,
      ToCudaDataType(p.output_dtype), p.ldc, count, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT);
  if (gemm_result == CUBLAS_STATUS_NOT_SUPPORTED) {
    return false;
  }
  CUBLAS_CHECK(gemm_result);
  return true;
}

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
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, NestedBatchGemm,
                infini_train::kernels::cuda::NestedBatchGemm)
