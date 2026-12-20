#include <stdint.h>

#include <type_traits>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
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
template <int BlockSize, class TIn, class TOut>
__global__ void ReduceRowsKernel(const TIn *input, TOut *output, int rows,
                                 int64_t row_stride, int64_t col_stride) {
  using BlockReduce = cub::BlockReduce<float, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t col = blockIdx.x;
  float sum = 0.0f;
  for (int64_t row = threadIdx.x; row < rows; row += blockDim.x)
    sum +=
        common::cuda::Cast<float>(input[row * row_stride + col * col_stride]);
  float reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) output[col] = common::cuda::Cast<TOut>(reduced);
}

void ReduceRows(const MatrixInput &g, Tensor &output) {
  if (!g.cols) return;
  auto device = output.GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  WriteOutput(output, [&](void *dst) {
    constexpr int threads = 256;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                                 DataType::kFLOAT16>(
        g.dtype,
        [&]<typename T>() {
          using Out =
              std::conditional_t<std::is_same_v<T, nv_bfloat16>, float, T>;
          ReduceRowsKernel<threads><<<g.cols, threads, 0, stream>>>(
              static_cast<const T *>(g.data), static_cast<Out *>(dst), g.rows,
              g.row_stride, g.col_stride);
        },
        "CUDA LinearBackwardBias");
    CUDA_CHECK(cudaGetLastError());
  });
}
}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCUDA, LinearForward,
                matrix::LinearForward<MatrixMultiply>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, LinearBackwardInput,
                matrix::LinearBackwardInput<MatrixMultiply>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, LinearBackwardWeight,
                matrix::LinearBackwardWeight<MatrixMultiply>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, LinearBackwardBias,
                matrix::LinearBackwardBias<ReduceRows>)
}  // namespace infini_train::kernels::cuda
