#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"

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
__global__ void MakeBatchPointers(void **pointers, const char *a, const char *b,
                                  char *c, int count, int heads,
                                  int64_t batch_a, int64_t batch_b,
                                  int64_t head_a, int64_t head_b,
                                  int64_t step_c, int64_t batch_c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int batch = i / heads, head = i % heads;
  pointers[i] = const_cast<char *>(a + batch * batch_a + head * head_a);
  pointers[count + i] = const_cast<char *>(b + batch * batch_b + head * head_b);
  pointers[2 * count + i] = c + batch * batch_c + head * step_c;
}
}  // namespace

void IndexedGemm(Device device, GemmParams p, int heads, int64_t batch_a,
                 int64_t batch_b) {
  auto impl = core::GetDeviceGuardImpl(device.type());
  auto handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  cudaStream_t stream;
  CUBLAS_CHECK(cublasGetStream(handle, &stream));
  const int count = p.batch_count;
  int64_t in_size = kDataTypeToSize.at(p.input_dtype),
          out_size = kDataTypeToSize.at(p.output_dtype);
  void **ptrs = nullptr;
  CUDA_CHECK(cudaMallocAsync(&ptrs, 3 * sizeof(void *) * count, stream));
  MakeBatchPointers<<<(count + 255) / 256, 256, 0, stream>>>(
      ptrs, static_cast<const char *>(p.A), static_cast<const char *>(p.B),
      static_cast<char *>(p.C), count, heads, batch_a * in_size,
      batch_b * in_size, p.stride_a * in_size, p.stride_b * in_size,
      p.stride_c * out_size,
      static_cast<int64_t>(p.m) * p.n * heads * out_size);
  CUDA_CHECK(cudaGetLastError());
  auto dtype = ToCudaDataType(p.input_dtype);
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, ToCublasOperation(p.trans_a), ToCublasOperation(p.trans_b), p.m,
      p.n, p.k, &p.alpha, ptrs, dtype, p.lda, ptrs + count, dtype, p.ldb,
      &p.beta, ptrs + 2 * count, ToCudaDataType(p.output_dtype), p.ldc, count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CUDA_CHECK(cudaFreeAsync(ptrs, stream));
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
