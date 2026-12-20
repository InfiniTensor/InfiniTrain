#include <stdint.h>

#include <algorithm>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/matrix.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cuda {
namespace {
template <class T>
__global__ void BiasCopyKernel(T *output, const T *bias, int64_t count,
                               int cols, int64_t stride) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step)
    output[i] = bias[(i % cols) * stride];
}

GemmTranspose Operation(bool logical, const MatrixInput &input) {
  return logical != input.transposed ? GemmTranspose::kTranspose
                                     : GemmTranspose::kNoTranspose;
}
}  // namespace

void MatrixMultiply(const matrix::Product &p, Tensor &output) {
  if (!output.NumElements()) return;
  const auto device = output.GetDevice();
  const auto &l = p.left;
  const auto &r = p.right;
  const int m = p.transpose_left ? l.cols : l.rows;
  const int k = p.transpose_left ? l.rows : l.cols;
  const int n = p.transpose_right ? r.rows : r.cols;
  const auto dtype = l.dtype;
  WriteOutput(output, [&](void *dst) {
    if (p.bias || !k) {
      auto stream =
          dynamic_cast<core::cuda::CudaStream *>(
              core::GetDeviceGuardImpl(device.type())->GetStream(device))
              ->cuda_stream();
      if (p.bias) {
        constexpr int threads = 256;
        const int64_t count = static_cast<int64_t>(m) * n;
        const auto blocks =
            std::min<int64_t>(65535, (count + threads - 1) / threads);
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                                     DataType::kFLOAT16>(
            dtype,
            [&]<typename T>() {
              BiasCopyKernel<<<blocks, threads, 0, stream>>>(
                  static_cast<T *>(dst), static_cast<const T *>(p.bias->data),
                  count, n, p.bias->col_stride);
            },
            "CUDA LinearForward");
        CUDA_CHECK(cudaGetLastError());
      } else {
        CUDA_CHECK(cudaMemsetAsync(dst, 0, output.SizeInBytes(), stream));
      }
      if (!k) return;
    }

    // The row-major result is C^T = op(R)^T op(L)^T in cuBLAS.
    // Only a prefilled Linear bias survives the product.
    const float beta = p.bias ? 1.f : 0.f;
    const auto trans_a = Operation(p.transpose_right, r);
    if (p.allow_gemv && m == 1 && dtype == DataType::kFLOAT32) {
      const bool transpose = trans_a == GemmTranspose::kTranspose;
      SgemvCuda(device, SgemvParams{
                            .trans = trans_a,
                            .m = transpose ? k : n,
                            .n = transpose ? n : k,
                            .A = static_cast<const float *>(r.data),
                            .lda = r.ld,
                            .x = static_cast<const float *>(l.data),
                            .incx = static_cast<int>(l.col_stride),
                            .y = static_cast<float *>(dst),
                            .beta = beta,
                        });
      return;
    }
    const bool batched = p.batches > 1;
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = trans_a,
            .trans_b = Operation(p.transpose_left, l),
            .m = n,
            .n = m,
            .k = k,
            .A = r.data,
            .lda = r.ld,
            .B = l.data,
            .ldb = l.ld,
            .C = dst,
            .ldc = n,
            .beta = beta,
            .batch_count = p.batches,
            .stride_a = batched ? int64_t{n} * k : 0,
            .stride_b = batched ? int64_t{m} * k : 0,
            .stride_c = batched ? int64_t{m} * n : 0,
            .input_dtype = dtype,
            .output_dtype = output.Dtype(),
        });
  });
}

REGISTER_KERNEL(Device::DeviceType::kCUDA, MatmulForward,
                matrix::MatmulForward<MatrixMultiply>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, MatmulBackwardInput,
                matrix::MatmulBackwardInput<MatrixMultiply>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, MatmulBackwardOther,
                matrix::MatmulBackwardOther<MatrixMultiply>)
}  // namespace infini_train::kernels::cuda
