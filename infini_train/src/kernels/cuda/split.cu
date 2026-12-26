#include <algorithm>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/transform_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"

namespace infini_train::kernels::cuda {
template <typename T>
__global__ void SplitForwardKernel(const T* input, T* output, int64_t total,
                                   int64_t input_span, int64_t output_span,
                                   int64_t start) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total)
    output[index] =
        input[SplitInputOffset(index, input_span, output_span, start)];
}

std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor>& input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto& input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());
  if (input_dims[dim] == 0) {
    return {std::make_shared<Tensor>(input_dims, input->Dtype(),
                                     input->GetDevice())};
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  auto dtype = input->Dtype();

  const int64_t extent = input_dims[dim];
  const auto inner = CheckedProductInt64(input_dims, dim + 1, input_dims.size(),
                                         "CUDA SplitForward inner size");
  const auto input_span =
      CheckedMulInt64(extent, inner, "CUDA SplitForward row");

  for (int64_t start = 0; start < extent;) {
    const auto width = std::min(split_size, extent - start);
    auto output_dims = input_dims;
    output_dims[dim] = width;
    auto output =
        std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
    const int64_t total = output->NumElements();
    outputs.push_back(output);
    const auto first = start * inner;
    start += width;
    if (!total) continue;
    constexpr int threads_per_block = 256;
    const int num_blocks =
        CheckedGridBlocks(total, threads_per_block, "CUDA SplitForward blocks");

    auto device = input->GetDevice();
    const auto& cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream*>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES,
                                 INFINI_LOGICAL_TYPES>(
        dtype,
        [=]<typename T>() {
          SplitForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<const T*>(input->DataPtr()),
              static_cast<T*>(output->DataPtr()), total, input_span,
              width * inner, first);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA SplitForward");
  }

  return outputs;
}

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t>& input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs) {
  return JoinSplitGradients(input_dims, split_size, dim, grad_outputs);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SPLIT_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_CUDA_SPLIT_KERNEL(SplitForward)
REGISTER_CUDA_SPLIT_KERNEL(SplitBackward)

#undef REGISTER_CUDA_SPLIT_KERNEL
