#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cstddef>
#include <cstdint>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"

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

bool MatchesStride(int64_t outer_stride, int64_t extent, int64_t inner_stride) {
  int64_t expected;
  return !__builtin_mul_overflow(extent, inner_stride, &expected) &&
         outer_stride == expected;
}

int64_t CheckedLinearOffset(int64_t index, int64_t stride, int64_t base = 0) {
  int64_t elements;
  CHECK(!__builtin_mul_overflow(index, stride, &elements));
  CHECK(!__builtin_add_overflow(base, elements, &elements));
  return elements;
}

int64_t CheckedByteOffset(int64_t elements, size_t elem_bytes) {
  int64_t bytes;
  CHECK(!__builtin_mul_overflow(elements, elem_bytes, &bytes));
  return bytes;
}

}  // namespace

void Gemm(Device device, GemmParams p) {
  CHECK_GE(p.batch_count, 0);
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

// Stage only matrix addresses for batches with independent axis strides.
__global__ void SetGemmPointers(GemmParams p, GroupedBatch batch,
                                int64_t in_bytes, int64_t out_bytes,
                                void **pointers) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t batch_count = p.batch_count;
  if (i >= batch_count) return;
  const int64_t group = i / batch.inner_count, head = i % batch.inner_count;
  const int64_t outer = group / batch.middle_count,
                middle = group % batch.middle_count;
  const auto *a =
      static_cast<const char *>(p.A) +
      (outer * batch.a_outer + middle * batch.a_middle + head * p.stride_a) *
          in_bytes;
  const auto *b =
      static_cast<const char *>(p.B) +
      (outer * batch.b_outer + middle * batch.b_middle + head * p.stride_b) *
          in_bytes;
  pointers[i] = const_cast<char *>(a);
  pointers[batch_count + i] = const_cast<char *>(b);
  pointers[2 * batch_count + i] =
      static_cast<char *>(p.C) + i * p.stride_c * out_bytes;
}

void GroupedGemm(Device device, GemmParams p, GroupedBatch batch) {
  CHECK_GE(p.batch_count, 0);
  CHECK_GE(batch.middle_count, 0);
  CHECK_GE(batch.inner_count, 0);
  // With k == 0, GEMM still has to apply beta to a nonempty output.
  if (!p.batch_count || !p.m || !p.n) return;
  const int64_t heads = batch.inner_count;
  const int64_t middle = batch.middle_count;
  CHECK_GT(heads, 0);
  CHECK_GT(middle, 0);
  const int64_t middle_heads =
      CheckedMulInt64(middle, heads, "GroupedGemm middle * heads");
  CHECK_EQ(p.batch_count % middle_heads, 0);
  const int64_t outer = p.batch_count / middle_heads;
  const size_t in_bytes = kDataTypeToSize.at(p.input_dtype);
  const size_t out_bytes = kDataTypeToSize.at(p.output_dtype);
  const auto *a = static_cast<const char *>(p.A);
  const auto *b = static_cast<const char *>(p.B);
  auto *c = static_cast<char *>(p.C);

  // Bound every axis before launching any GEMM, including the pointer kernel.
  const auto check_input_span = [&](int64_t outer_stride, int64_t middle_stride,
                                    int64_t inner_stride) {
    int64_t low = 0, high = 0;
    const auto add_axis = [&](int64_t count, int64_t stride) {
      auto &bound = stride < 0 ? low : high;
      bound = CheckedLinearOffset(count - 1, stride, bound);
    };
    add_axis(outer, outer_stride);
    add_axis(middle, middle_stride);
    add_axis(heads, inner_stride);
    CheckedByteOffset(low, in_bytes);
    CheckedByteOffset(high, in_bytes);
  };
  check_input_span(batch.a_outer, batch.a_middle, p.stride_a);
  check_input_span(batch.b_outer, batch.b_middle, p.stride_b);
  const auto output_offset = [&](int64_t index) {
    return CheckedByteOffset(CheckedLinearOffset(index, p.stride_c), out_bytes);
  };
  output_offset(p.batch_count - 1);

  // Merge adjacent axes only when both operands advance at a constant stride.
  const bool merge_outer =
      middle == 1 || outer <= 1 ||
      (MatchesStride(batch.a_outer, middle, batch.a_middle) &&
       MatchesStride(batch.b_outer, middle, batch.b_middle));
  const bool merge_inner =
      heads == 1 || (MatchesStride(batch.a_middle, heads, p.stride_a) &&
                     MatchesStride(batch.b_middle, heads, p.stride_b));
  if (merge_outer || merge_inner) {
    int64_t groups = merge_outer ? outer * middle : outer;
    int64_t group_size = merge_outer ? heads : middle_heads;
    const bool group_by_middle = merge_outer && middle > 1;
    int64_t group_stride_a = group_by_middle ? batch.a_middle : batch.a_outer;
    int64_t group_stride_b = group_by_middle ? batch.b_middle : batch.b_outer;
    const bool step_by_head = merge_outer || heads > 1;
    const int64_t inner_stride_a = step_by_head ? p.stride_a : batch.a_middle;
    const int64_t inner_stride_b = step_by_head ? p.stride_b : batch.b_middle;

    if (groups <= 1 ||
        (MatchesStride(group_stride_a, group_size, inner_stride_a) &&
         MatchesStride(group_stride_b, group_size, inner_stride_b))) {
      groups = 1;
      group_size = p.batch_count;
      group_stride_a = 0;
      group_stride_b = 0;
    }
    if (UseGroupedGemmHostLoop(p, groups, group_size)) {
      auto group = p;
      group.batch_count = CheckedInt32(group_size, "GroupedGemm group_size");
      group.stride_a = group_size > 1 ? inner_stride_a : 0;
      group.stride_b = group_size > 1 ? inner_stride_b : 0;
      group.stride_c = group_size > 1 ? p.stride_c : 0;
      for (int64_t g = 0; g < groups; ++g) {
        group.A = a + CheckedByteOffset(CheckedLinearOffset(g, group_stride_a),
                                        in_bytes);
        group.B = b + CheckedByteOffset(CheckedLinearOffset(g, group_stride_b),
                                        in_bytes);
        group.C = c + output_offset(CheckedLinearOffset(g, group_size));
        Gemm(device, group);
      }
      return;
    }
  } else if (UseGroupedGemmHostLoop(p, outer * middle, heads)) {
    auto group = p;
    group.batch_count = CheckedInt32(heads, "GroupedGemm heads");
    for (int64_t i = 0; i < outer; ++i) {
      const auto a_base = CheckedLinearOffset(i, batch.a_outer);
      const auto b_base = CheckedLinearOffset(i, batch.b_outer);
      const auto c_base = CheckedLinearOffset(i, middle_heads);
      for (int64_t j = 0; j < middle; ++j) {
        group.A =
            a + CheckedByteOffset(
                    CheckedLinearOffset(j, batch.a_middle, a_base), in_bytes);
        group.B =
            b + CheckedByteOffset(
                    CheckedLinearOffset(j, batch.b_middle, b_base), in_bytes);
        group.C = c + output_offset(CheckedLinearOffset(j, heads, c_base));
        Gemm(device, group);
      }
    }
    return;
  }

  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto *runtime_stream = runtime->GetStream(device);
  auto stream =
      static_cast<core::cuda::CudaStream *>(runtime_stream)->cuda_stream();
  auto handle =
      static_cast<core::cuda::CudaBlasHandle *>(runtime->GetBlasHandle(device))
          ->cublas_handle();
  const auto input = ToCudaDataType(p.input_dtype),
             output = ToCudaDataType(p.output_dtype);
  const int blocks =
      CheckedGridBlocks(p.batch_count, 128, "SetGemmPointers blocks");
  void **pointers;
  runtime->MallocAsync(reinterpret_cast<void **>(&pointers),
                       3ULL * p.batch_count * sizeof(void *), runtime_stream);
  SetGemmPointers<<<blocks, 128, 0, stream>>>(p, batch, in_bytes, out_bytes,
                                              pointers);
  CUDA_CHECK(cudaGetLastError());
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, ToCublasOperation(p.trans_a), ToCublasOperation(p.trans_b), p.m,
      p.n, p.k, &p.alpha, pointers, input, p.lda, pointers + p.batch_count,
      input, p.ldb, &p.beta, pointers + 2LL * p.batch_count, output, p.ldc,
      p.batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  runtime->FreeAsync(pointers, runtime_stream);
}

void SgemvCuda(const Device &device, const SgemvParams &p) {
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetBlasHandle(device))
          ->cublas_handle();
  CUBLAS_CHECK(cublasSgemv(blas_handle, ToCublasOperation(p.trans), p.m, p.n,
                           &p.alpha, p.a, p.lda, p.x, p.incx, &p.beta, p.y,
                           p.incy));
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA, Gemm,
                                  infini_train::kernels::cuda::Gemm, false,
                                  false)

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  GroupedGemm,
                                  infini_train::kernels::cuda::GroupedGemm,
                                  false, false)
