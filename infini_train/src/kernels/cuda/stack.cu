#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
template <typename T>
__global__ void StackForwardKernel(const T **inputs, T *output, int64_t N,
                                   int64_t D, int64_t num_inputs) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = N * num_inputs * D;

  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t s = (idx / D) % num_inputs;
  int64_t n = idx / (D * num_inputs);

  const T *input = inputs[s];
  output[idx] = input[n * D + d];
}

std::shared_ptr<Tensor> StackForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  CHECK(!inputs.empty());

  const auto &base_dims = inputs[0]->Dims();
  auto dtype = inputs[0]->Dtype();
  if (dim < 0) {
    dim += base_dims.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, base_dims.size());
  for (const auto &input : inputs) {
    CHECK(input->Dims() == base_dims);
    CHECK(input->Dtype() == dtype)
        << "StackForward inputs must have the same dtype";
  }

  std::vector<int64_t> out_dims = base_dims;
  out_dims.insert(out_dims.begin() + dim, inputs.size());
  auto output =
      std::make_shared<Tensor>(out_dims, dtype, inputs[0]->GetDevice());

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    1, std::multiplies<int64_t>());
  const int64_t D = std::accumulate(base_dims.begin() + dim, base_dims.end(), 1,
                                    std::multiplies<int64_t>());
  const int64_t num_inputs = inputs.size();

  auto device = output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * num_inputs * D;
  int threads_per_block = 256;
  int num_blocks = (total + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        std::vector<const T *> host_input_ptrs;
        for (const auto &t : inputs) {
          host_input_ptrs.push_back(static_cast<const T *>(t->DataPtr()));
        }

        const T **device_input_ptrs;
        cudaMallocAsync(&device_input_ptrs, sizeof(T *) * num_inputs, stream);
        cudaMemcpyAsync(device_input_ptrs, host_input_ptrs.data(),
                        sizeof(T *) * num_inputs, cudaMemcpyHostToDevice,
                        stream);

        StackForwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            device_input_ptrs, static_cast<T *>(output->DataPtr()), N, D,
            num_inputs);

        cudaFreeAsync(device_input_ptrs, stream);
      },
      "CUDA StackForward");

  return output;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_STACK_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_STACK_KERNEL(StackForward)

#undef REGISTER_CUDA_STACK_KERNEL
