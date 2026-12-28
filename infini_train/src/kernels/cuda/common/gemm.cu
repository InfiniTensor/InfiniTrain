#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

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

// Batch prefixes such as [B,H,T,D] after a B,T,H,D transpose do not
// necessarily flatten to a single stride. Build only the device address table.
struct BatchIndex {
  int rank;
  int output_heads;
  size_t head_bytes;
  int64_t dims[StridedIndex::kMaxRank];
  int64_t a[StridedIndex::kMaxRank];
  int64_t b[StridedIndex::kMaxRank];
};

__global__ void BatchPointers(void **table, BatchIndex meta,
                              const unsigned char *a, const unsigned char *b,
                              unsigned char *c, int count, size_t in_bytes,
                              size_t out_pitch) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  int index = i;
  size_t x = 0, y = 0;
  for (int d = meta.rank - 1; d >= 0; --d) {
    const int coordinate = index % meta.dims[d];
    index /= meta.dims[d];
    x += coordinate * meta.a[d];
    y += coordinate * meta.b[d];
  }
  table[i] = const_cast<unsigned char *>(a + x * in_bytes);
  table[count + i] = const_cast<unsigned char *>(b + y * in_bytes);
  // A token-major result interleaves disjoint head slices of each row.
  // The leading dimension advances one full token, across all heads.
  size_t out_offset = i * out_pitch;
  if (meta.output_heads > 1) {
    const int head = i % meta.output_heads;
    out_offset = (i - head) * out_pitch + head * meta.head_bytes;
  }
  table[2 * count + i] = c + out_offset;
}
}  // namespace

void ViewGemm(Device device, GemmParams p, const Tensor &a, const Tensor &b,
              int output_heads) {
  if (!p.m || !p.n || !p.batch_count) {
    return;
  }
  // The upstream dense dispatch already has the right leading dimensions
  // and batch pitches. It does not need a stream lookup or a pointer table.
  if (output_heads == 1 && p.k && a.IsContiguous() && b.IsContiguous()) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
    return;
  }
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto stream = dynamic_cast<core::cuda::CudaStream *>(impl->GetStream(device))
                    ->cuda_stream();
  if (!p.k) {
    CUDA_CHECK(cudaMemsetAsync(p.C, 0,
                               static_cast<size_t>(p.m) * p.n * p.batch_count *
                                   kDataTypeToSize.at(p.output_dtype),
                               stream));
    return;
  }
  auto adjust = [&](const Tensor &tensor, GemmTranspose &op, int &pitch,
                    long long &batch) {
    if (p.batch_count == 1 && tensor.IsContiguous()) {
      return;
    }
    auto matrix = (p.batch_count == 1 ? layout::LinearMatrix(tensor)
                                      : layout::DescribeMatrix(tensor))
                      .value();
    if (matrix.transposed) {
      op = op == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                           : GemmTranspose::kTranspose;
    }
    pitch = matrix.leading_dim;
    batch = p.batch_count > 1 ? matrix.batch_stride : 0;
  };
  adjust(a, p.trans_a, p.lda, p.stride_a);
  adjust(b, p.trans_b, p.ldb, p.stride_b);
  if (output_heads == 1 &&
      (p.batch_count == 1 || (p.stride_a > 0 && p.stride_b > 0))) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
    return;
  }
  BatchIndex index{};
  index.output_heads = output_heads;
  index.head_bytes = p.m * kDataTypeToSize.at(p.output_dtype);
  if (output_heads > 1) {
    CHECK_EQ(p.batch_count % output_heads, 0);
    p.ldc = output_heads * p.m;
  }
  index.rank = static_cast<int>(a.Dims().size()) - 2;
  CHECK_LE(index.rank, StridedIndex::kMaxRank);
  for (int d = 0; d < index.rank; ++d) {
    index.dims[d] = a.Dims()[d];
    index.a[d] = a.Strides()[d];
    index.b[d] = b.Strides()[d];
  }
  const int count = p.batch_count;
  Tensor storage({3LL * count}, DataType::kINT64, device);
  auto **table = static_cast<void **>(storage.DataPtr());
  BatchPointers<<<(count + 127) / 128, 128, 0, stream>>>(
      table, index, static_cast<const unsigned char *>(p.A),
      static_cast<const unsigned char *>(p.B),
      static_cast<unsigned char *>(p.C), count,
      kDataTypeToSize.at(p.input_dtype),
      p.stride_c * kDataTypeToSize.at(p.output_dtype));
  CUDA_CHECK(cudaGetLastError());
  const auto handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  const auto type = ToCudaDataType(p.input_dtype);
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, ToCublasOperation(p.trans_a), ToCublasOperation(p.trans_b), p.m,
      p.n, p.k, &p.alpha, table, type, p.lda, table + count, type, p.ldb,
      &p.beta, table + 2 * count, ToCudaDataType(p.output_dtype), p.ldc, count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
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
