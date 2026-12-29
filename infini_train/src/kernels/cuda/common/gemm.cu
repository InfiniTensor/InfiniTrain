#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
#include "infini_train/src/kernels/cuda/common/launch_trace.h"
#endif

#include <cstdint>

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

namespace {
struct BatchOffsets {
  int64_t batch, head, repeat;
  __host__ __device__ int64_t Offset(int batch_index, int head_index,
                                     int replica) const {
    return batch_index * batch + head_index * head + replica * repeat;
  }
};

__global__ void FillBatchPointers(GemmParams params, BatchOffsets left,
                                  BatchOffsets right, BatchOffsets dest,
                                  int heads, int repeats, size_t input_bytes,
                                  size_t output_bytes, void **pointers) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= params.batch_count) return;
  const int group = index / repeats;
  const int batch = group / heads, head = group % heads,
            replica = index % repeats;
  auto inputs = reinterpret_cast<const void **>(static_cast<void *>(pointers));
  inputs[index] = static_cast<const char *>(params.A) +
                  left.Offset(batch, head, replica) * input_bytes;
  inputs[static_cast<size_t>(params.batch_count) + index] =
      static_cast<const char *>(params.B) +
      right.Offset(batch, head, replica) * input_bytes;
  pointers[2LL * params.batch_count + index] =
      static_cast<char *>(params.C) +
      dest.Offset(batch, head, replica) * output_bytes;
}
}  // namespace

void BatchGemm(Device device, const MatrixOperand &left,
               const MatrixOperand &right, GemmParams params,
               const Tensor *output) {
  const auto &dims = left.tensor->Dims();
  if ((!output && dims.size() != 5) || params.batch_count <= 1)
    return Gemm(device, params);
  const auto axes = dims.size() - 2;
  const auto left_step = stride::FlattenedStride(*left.tensor, axes, 0);
  const auto right_step = stride::FlattenedStride(*right.tensor, axes, 0);
  const auto dest_step =
      output ? stride::FlattenedStride(*output, axes, 0) : params.stride_c;
  if (left_step >= 0 && right_step >= 0 && dest_step >= 0) {
    params.stride_c = dest_step;
    params.stride_a = left_step;
    params.stride_b = right_step;
    return Gemm(device, params);
  }
  core::DeviceGuard guard(device);
  const auto &ls = left.tensor->Strides(), &rs = right.tensor->Strides();
  const int repeats = axes == 3 ? dims[2] : 1;
  const auto dest =
      output ? BatchOffsets{output->Strides()[0], output->Strides()[1],
                            axes == 3 ? output->Strides()[2] : 0}
             : BatchOffsets{dims[1] * repeats * params.stride_c,
                            repeats * params.stride_c, params.stride_c};
  const BatchOffsets lhs{ls[0], ls[1], ls[2]}, rhs{rs[0], rs[1], rs[2]};
  const auto input_bytes = kDataTypeToSize.at(params.input_dtype);
  const auto output_bytes = kDataTypeToSize.at(params.output_dtype);
  // Misaligned half-precision pointer batches can fault even for odd K.
  // Conservatively check 16-byte alignment across all active batch axes.
  if (input_bytes == 2) {
    constexpr size_t alignment = 16;
    auto aligned = [&](const void *base, BatchOffsets offsets, size_t width) {
      return reinterpret_cast<std::uintptr_t>(base) % alignment == 0 &&
             (dims[0] == 1 || (offsets.batch * width) % alignment == 0) &&
             (dims[1] == 1 || (offsets.head * width) % alignment == 0) &&
             (repeats == 1 || (offsets.repeat * width) % alignment == 0);
    };
    if (!aligned(params.A, lhs, input_bytes) ||
        !aligned(params.B, rhs, input_bytes) ||
        !aligned(params.C, dest, output_bytes)) {
      // Merge an axis only if all three address sequences stay affine.
      // Keep broadcasts in the outer loop so grouped strides are positive.
      auto run = params;
      run.batch_count = 1;
      run.stride_a = run.stride_b = run.stride_c = 0;
      auto fold = [&](int &count, int64_t a, int64_t b, int64_t c) {
        if (count <= 1 || a <= 0 || b <= 0 || c <= 0) return;
        auto follows = [&](int64_t outer, int64_t step) {
          return outer % run.batch_count == 0 &&
                 outer / run.batch_count == step;
        };
        if (run.batch_count == 1) {
          run.stride_a = a;
          run.stride_b = b;
          run.stride_c = c;
        } else if (!follows(a, run.stride_a) || !follows(b, run.stride_b) ||
                   !follows(c, run.stride_c)) {
          return;
        }
        run.batch_count *= count;
        count = 1;
      };
      int batches = dims[0], heads = dims[1], replicas = repeats;
      fold(replicas, lhs.repeat, rhs.repeat, dest.repeat);
      fold(heads, lhs.head, rhs.head, dest.head);
      fold(batches, lhs.batch, rhs.batch, dest.batch);
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
      last_gemm_group_size = run.batch_count;
#endif
      for (int i = 0; i < batches; ++i)
        for (int j = 0; j < heads; ++j)
          for (int r = 0; r < replicas; ++r) {
            run.A = static_cast<const char *>(params.A) +
                    lhs.Offset(i, j, r) * input_bytes;
            run.B = static_cast<const char *>(params.B) +
                    rhs.Offset(i, j, r) * input_bytes;
            run.C = static_cast<char *>(params.C) +
                    dest.Offset(i, j, r) * output_bytes;
            Gemm(device, run);
          }
      return;
    }
  }
  auto handle =
      static_cast<core::cuda::CudaBlasHandle *>(
          core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
          ->cublas_handle();
  cudaStream_t stream;
  CUBLAS_CHECK(cublasGetStream(handle, &stream));
  void **pointers;
  CUDA_CHECK(cudaMallocAsync(&pointers, 3 * sizeof(void *) * params.batch_count,
                             stream));
  FillBatchPointers<<<1 + (params.batch_count - 1) / 128, 128, 0, stream>>>(
      params, lhs, rhs, dest, dims[1], repeats, input_bytes, output_bytes,
      pointers);
  CUDA_CHECK(cudaGetLastError());
  auto type = ToCudaDataType(params.input_dtype);
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, ToCublasOperation(params.trans_a),
      ToCublasOperation(params.trans_b), params.m, params.n, params.k,
      &params.alpha, pointers, type, params.lda, pointers + params.batch_count,
      type, params.ldb, &params.beta, pointers + 2LL * params.batch_count,
      ToCudaDataType(params.output_dtype), params.ldc, params.batch_count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CUDA_CHECK(cudaFreeAsync(pointers, stream));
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
