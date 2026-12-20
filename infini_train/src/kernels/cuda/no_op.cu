#include <cstdint>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(input->NumElements(), num_elements);

  auto strides = input->ComputeViewStrides(dims);
  CHECK(strides.has_value());
  auto output = std::make_shared<Tensor>(*input, 0, dims, *strides);
  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, grad_output->NumElements());

  auto strides = grad_output->ComputeViewStrides(dims);
  CHECK(strides.has_value());
  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims, *strides);
  return grad_input;
}

template <typename T>
__global__ void ContiguousKernel(const T *input, T *output, const int64_t *dims,
                                 const int64_t *strides, int64_t ndim,
                                 int64_t num_elements) {
  const int64_t linear = blockIdx.x * blockDim.x + threadIdx.x;
  if (linear >= num_elements) {
    return;
  }
  int64_t remaining = linear;
  int64_t source_offset = 0;
  for (int64_t dim = ndim - 1; dim >= 0; --dim) {
    const int64_t coordinate = remaining % dims[dim];
    remaining /= dims[dim];
    source_offset += coordinate * strides[dim];
  }
  output[linear] = input[source_offset];
}

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  if (input->IsContiguous()) {
    return input;
  }
  CHECK_LE(input->Dims().size(), 16);

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const int64_t ndim = input->Dims().size();
  std::vector<int64_t> metadata;
  metadata.reserve(2 * ndim);
  metadata.insert(metadata.end(), input->Dims().begin(), input->Dims().end());
  metadata.insert(metadata.end(), input->Strides().begin(),
                  input->Strides().end());

  int64_t *device_metadata = nullptr;
  cudaMallocAsync(&device_metadata, metadata.size() * sizeof(int64_t), stream);
  cudaMemcpyAsync(device_metadata, metadata.data(),
                  metadata.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  constexpr int threads_per_block = 256;
  const int num_blocks =
      (input->NumElements() + threads_per_block - 1) / threads_per_block;
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ContiguousKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), device_metadata,
            device_metadata + ndim, ndim, input->NumElements());
      },
      "CUDA ContiguousForward");
  cudaFreeAsync(device_metadata, stream);
  return output;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)
REGISTER_CUDA_NO_OP_KERNEL(ContiguousForward)

#undef REGISTER_CUDA_NO_OP_KERNEL
