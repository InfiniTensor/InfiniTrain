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

namespace {

// 校验 [lo, hi] 上的维可拍平成单一 stride（由内向外满足
// strides[i] == strides[inner] * prod(dims[inner..i+1])），并返回该 stride。
// size == 1 的维不贡献偏移，直接跳过；区间内全为 size == 1 时返回 0。
bool FlatBatchStride(const std::vector<int64_t> &dims,
                     const std::vector<int64_t> &strides, int64_t lo,
                     int64_t hi, int64_t *out_stride) {
  int64_t covered = 1;
  int64_t base = 0;
  bool has_base = false;
  for (int64_t i = hi; i >= lo; --i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!has_base) {
      has_base = true;
      base = strides[i];
    } else if (strides[i] != base * covered) {
      return false;
    }
    covered *= dims[i];
  }
  *out_stride = has_base ? base : 0;
  return true;
}

}  // namespace

std::optional<int64_t> PlanGemmBatchSplit(const Tensor &a, const Tensor &b) {
  const auto &dims = a.Dims();
  if (dims.size() < 2 || b.Dims().size() != dims.size()) {
    return std::nullopt;
  }
  const int64_t last_batch = static_cast<int64_t>(dims.size()) - 3;
  if (last_batch < 0) {
    return 0;
  }
  // 取最小的 k：两个操作数都在 [k, last_batch]（内层）和 [0, k-1]（外层）上
  // 可拍平。k 越小，单次 cuBLAS 调用覆盖的 batch 越多。
  for (int64_t k = 0; k <= last_batch; ++k) {
    int64_t unused = 0;
    const bool outer_ok =
        (k == 0) || (FlatBatchStride(dims, a.Strides(), 0, k - 1, &unused) &&
                     FlatBatchStride(b.Dims(), b.Strides(), 0, k - 1, &unused));
    if (!outer_ok) {
      continue;
    }
    if (FlatBatchStride(dims, a.Strides(), k, last_batch, &unused) &&
        FlatBatchStride(b.Dims(), b.Strides(), k, last_batch, &unused)) {
      return k;
    }
  }
  return std::nullopt;
}

std::optional<GemmMatrixView> TryGetGemmMatrixView(const Tensor &tensor,
                                                   bool want_transpose,
                                                   int64_t batch_split) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  if (dims.size() < 2) {
    return std::nullopt;
  }

  const int64_t rows = dims[dims.size() - 2];
  const int64_t cols = dims[dims.size() - 1];
  // 退化维（size <= 1）在 cuBLAS 里没有可依赖的步长语义，交给回退路径。
  if (rows <= 1 || cols <= 1) {
    return std::nullopt;
  }
  const int64_t stride_rows = strides[strides.size() - 2];
  const int64_t stride_cols = strides[strides.size() - 1];

  GemmMatrixView view;
  if (stride_cols == 1) {
    // 内存里就是列主序的 (cols x rows) 矩阵，即逻辑矩阵的转置。
    view.trans = want_transpose ? GemmTranspose::kNoTranspose
                                : GemmTranspose::kTranspose;
    view.ld = static_cast<int>(stride_rows);
  } else if (stride_rows == 1) {
    // 内存里就是列主序的 (rows x cols) 矩阵，即逻辑矩阵本身。
    view.trans = want_transpose ? GemmTranspose::kTranspose
                                : GemmTranspose::kNoTranspose;
    view.ld = static_cast<int>(stride_cols);
  } else {
    return std::nullopt;
  }
  if (view.ld <= 0) {
    return std::nullopt;
  }

  // 内层 batch [batch_split, ndim-3] 交给 cuBLAS strided-batched，
  // 外层 batch [0, batch_split-1] 由调用方循环。
  const int64_t last_batch = static_cast<int64_t>(dims.size()) - 3;
  view.inner_count = 1;
  view.batch_stride = 0;
  view.outer_count = 1;
  view.outer_stride = 0;
  if (last_batch >= batch_split) {
    if (!FlatBatchStride(dims, strides, batch_split, last_batch,
                         &view.batch_stride)) {
      return std::nullopt;
    }
    for (int64_t i = batch_split; i <= last_batch; ++i) {
      view.inner_count *= dims[i];
    }
    if (view.inner_count == 1) {
      view.batch_stride = 0;
    }
  }
  if (batch_split > 0) {
    int64_t outer_stride = 0;
    if (!FlatBatchStride(dims, strides, 0, batch_split - 1, &outer_stride)) {
      return std::nullopt;
    }
    for (int64_t i = 0; i < batch_split; ++i) {
      view.outer_count *= dims[i];
    }
    view.outer_stride = view.outer_count > 1 ? outer_stride : 0;
  }
  return view;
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
