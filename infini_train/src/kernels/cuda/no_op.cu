#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
// Gathers the logical row-major element order of a strided input into a dense
// output. Elements are copied byte-wise so every dtype is supported, mirroring
// the CPU kernel.
__global__ void StridedGatherKernel(const uint8_t *input, uint8_t *output,
                                    const int64_t *dims, const int64_t *strides,
                                    int num_dims, int64_t total_elements,
                                    int64_t elem_size) {
  int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  int64_t remaining = out_idx;
  for (int d = num_dims - 1; d >= 0; --d) {
    const int64_t coord = remaining % dims[d];
    remaining /= dims[d];
    in_index += coord * strides[d];
  }

  const uint8_t *src = input + in_index * elem_size;
  uint8_t *dst = output + out_idx * elem_size;
  for (int64_t byte = 0; byte < elem_size; ++byte) {
    dst[byte] = src[byte];
  }
}
}  // namespace

std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(input->NumElements(), num_elements);

  if (input->IsContiguous()) {
    // Dense layouts can be reinterpreted as a different shape without copying.
    return std::make_shared<Tensor>(*input, 0, dims);
  }

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());

  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const int64_t elem_size = kDataTypeToSize.at(input->Dtype());

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t *dims_dev = nullptr;
  int64_t *strides_dev = nullptr;
  cudaMallocAsync(&dims_dev, in_dims.size() * sizeof(int64_t), stream);
  cudaMallocAsync(&strides_dev, in_strides.size() * sizeof(int64_t), stream);
  cudaMemcpyAsync(dims_dev, in_dims.data(), in_dims.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(strides_dev, in_strides.data(),
                  in_strides.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  const int threads_per_block = 256;
  const int num_blocks =
      (num_elements + threads_per_block - 1) / threads_per_block;
  StridedGatherKernel<<<num_blocks, threads_per_block, 0, stream>>>(
      static_cast<const uint8_t *>(input->DataPtr()),
      static_cast<uint8_t *>(output->DataPtr()), dims_dev, strides_dev,
      static_cast<int>(in_dims.size()), num_elements, elem_size);

  cudaFreeAsync(dims_dev, stream);
  cudaFreeAsync(strides_dev, stream);

  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, grad_output->NumElements());

  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims);
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CUDA_NO_OP_KERNEL
