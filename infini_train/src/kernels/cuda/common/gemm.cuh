#pragma once

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/cuda/common/launch.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {

struct MatrixOperand {
  std::shared_ptr<Tensor> tensor;
  bool swapped;
  int ld;
  int64_t batch_stride;

  GemmTranspose Op(bool transpose) const {
    return swapped != transpose ? GemmTranspose::kTranspose
                                : GemmTranspose::kNoTranspose;
  }
};

inline MatrixOperand Matrix(const char *kernel, std::shared_ptr<Tensor> tensor,
                            bool flatten_rows, bool grouped = false) {
  const auto &dims = tensor->Dims();
  const int rank = static_cast<int>(dims.size());
  const int64_t cols = dims.back();
  const int64_t rows =
      flatten_rows && cols ? tensor->NumElements() / cols : dims[rank - 2];
  if (!tensor->IsContiguous()) {
    const auto &strides = tensor->Strides();
    const int64_t row = flatten_rows
                            ? stride::FlattenedStride(*tensor, rank - 1, cols)
                            : strides[rank - 2];
    const int64_t col = strides.back();
    const int64_t batch = grouped ? strides[2]
                          : flatten_rows
                              ? 0
                              : stride::FlattenedStride(*tensor, rank - 2, 0);
    if (batch >= 0 && (cols == 1 || col == 1) && (rows == 1 || row >= cols))
      return {tensor, false, CheckedGemmInt(rows == 1 ? cols : row), batch};
    if (batch >= 0 && (rows == 1 || row == 1) && (cols == 1 || col >= rows))
      return {tensor, true, CheckedGemmInt(cols == 1 ? rows : col), batch};
    tensor =
        stride::MaterializeInKernel(kernel, tensor, "non-affine GEMM layout");
  }
  return {tensor, false, CheckedGemmInt(cols), rows * cols};
}

/**
 * Execute the GEMM described by `p` via the CUDA backend.
 *
 * Arguments are passed by value to match Dispatcher function erasure reliably.
 */
void Gemm(Device device, GemmParams p);
void BatchGemm(Device device, const MatrixOperand &left,
               const MatrixOperand &right, GemmParams params,
               const Tensor *output = nullptr);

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

}  // namespace infini_train::kernels::cuda
