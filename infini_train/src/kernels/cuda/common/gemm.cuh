#pragma once

#include <optional>

#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

/**
 * 描述一个可以直接交给 cuBLAS 的矩阵操作数：cuBLAS 按列主序 + leading
 * dimension 解释指针，因此"逻辑行主序 + 任意 strides"的视图常常无需物化。
 */
struct GemmMatrixView {
  GemmTranspose trans = GemmTranspose::kNoTranspose;
  int ld = 0;
  // 交给 cuBLAS 的 batch_count（内层可拍平的 batch 元素数）。
  int64_t inner_count = 1;
  // 需要调用方自行循环的外层 batch 次数（head 维交错在存储中的布局）。
  int64_t outer_count = 1;
  // 内层相邻矩阵之间的元素偏移；inner_count == 1 时为 0。
  int64_t batch_stride = 0;
  // 外层循环每次前进的元素偏移；outer_count == 1 时为 0。
  int64_t outer_stride = 0;
};

/**
 * 为一对共享前置 batch 维的操作数选择 batch 切分点 k：
 * 内层 [k, ndim-3] 交给 cuBLAS strided-batched，外层 [0, k-1] 由调用方按
 * outer_count 循环。取"能让两个操作数在这两段上各自可拍平"的最小 k，
 * 从而尽量把更多 batch 维压进 cuBLAS 的单次调用里。
 * 返回 std::nullopt 表示无法切成至多两段（需要物化连续副本）。
 */
std::optional<int64_t> PlanGemmBatchSplit(const Tensor &a, const Tensor &b);

/**
 * 尝试把 tensor 的最后两维零拷贝映射为 cuBLAS 矩阵，失败返回 std::nullopt。
 *
 * want_transpose == true  表示 cuBLAS 侧看到的是"逻辑矩阵的转置"
 *                         （Matmul/Linear 需要把行主序 output 转置后交给列主序
 *                         cuBLAS，故前向/反向的多数操作数都走这条）；
 * want_transpose == false 表示 cuBLAS 侧看到的就是逻辑矩阵本身。
 * batch_split 为 PlanGemmBatchSplit 给出的切分点。
 *
 * 映射规则（逻辑最后两维 [r, c]，步长 (s_r, s_c)）：
 *   s_c == 1 -> 内存即列主序 (c x r)，trans = N, ld = s_r；
 *   s_r == 1 -> 内存即列主序 (r x c)，trans = T, ld = s_c。
 * 只有"最后一维连续"或"倒数第二维连续"的视图可映射，否则返回 nullopt，
 * 由调用方回退到物化连续副本。
 */
std::optional<GemmMatrixView> TryGetGemmMatrixView(const Tensor &tensor,
                                                   bool want_transpose,
                                                   int64_t batch_split);

/**
 * Execute the GEMM described by `p` via the CUDA backend.
 *
 * Arguments are passed by value to match Dispatcher function erasure reliably.
 */
void Gemm(Device device, GemmParams p);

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
