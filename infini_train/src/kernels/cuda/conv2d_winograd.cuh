#pragma once

#include <cstddef>
#include <cstdint>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train::kernels::cuda {

// Shared Conv2d helpers implemented in conv2d.cu.

// Row-major C[M, N] = alpha * op(A)[M, K] * op(B)[K, N] + beta * C through the
// registered "Gemm" kernel (strided-batched when batch_count > 1).
void RowMajorGemm(const Device &device, bool trans_a, bool trans_b, int64_t m,
                  int64_t n, int64_t k, const void *a, const void *b, void *c,
                  float alpha, float beta, DataType input_dtype,
                  DataType output_dtype, int64_t batch_count = 1,
                  int64_t stride_a = 0, int64_t stride_b = 0,
                  int64_t stride_c = 0);

// Same as above with input_dtype == output_dtype == dtype.
void RowMajorGemm(const Device &device, bool trans_a, bool trans_b, int64_t m,
                  int64_t n, int64_t k, const void *a, const void *b, void *c,
                  float alpha, float beta, DataType dtype,
                  int64_t batch_count = 1, int64_t stride_a = 0,
                  int64_t stride_b = 0, int64_t stride_c = 0);

// Balanced number of samples per chunk so that `elems_per_sample` scratch
// elements per sample stay within the Conv2d scratch budget and
// cur_n * hw_out fits a cuBLAS int32 GEMM dimension.
int64_t ComputeChunkBatchSize(int64_t n, int64_t hw_out,
                              int64_t elems_per_sample, size_t elem_size);

// Winograd F(2x2, 3x3) for FP32 3x3 / stride 1 / pad 1 / groups 1 Conv2d
// (implemented in conv2d_winograd.cu). Tensors are contiguous NCHW; the output
// spatial size equals the input spatial size (h, w).
struct Winograd3x3Shape {
  int64_t n;
  int64_t c_in;
  int64_t c_out;
  int64_t h;
  int64_t w;
};

// y[n, c_out, h, w] = conv(x[n, c_in, h, w], weight[c_out, c_in, 3, 3]) + bias.
// `bias` may be nullptr.
void Winograd3x3Forward(const Device &device, const Winograd3x3Shape &shape,
                        const float *x, const float *weight, const float *bias,
                        float *y);

// grad_input[n, c_in, h, w] from grad_output[n, c_out, h, w].
void Winograd3x3BackwardInput(const Device &device,
                              const Winograd3x3Shape &shape, const float *dy,
                              const float *weight, float *dx);

// grad_weight[c_out, c_in, 3, 3] from grad_output and input.
void Winograd3x3BackwardWeight(const Device &device,
                               const Winograd3x3Shape &shape, const float *dy,
                               const float *x, float *dw);

}  // namespace infini_train::kernels::cuda
