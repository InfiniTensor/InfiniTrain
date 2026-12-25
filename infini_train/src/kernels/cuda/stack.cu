#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/dense_pointers.cuh"
#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cuda {
template <typename T>
__global__ void StackForwardKernel(const T **inputs, T *output, int64_t N,
                                   int64_t D, int64_t num_inputs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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
                                    1LL, std::multiplies<int64_t>());
  const int64_t D = std::accumulate(base_dims.begin() + dim, base_dims.end(),
                                    1LL, std::multiplies<int64_t>());
  const int64_t num_inputs = inputs.size();

  auto device = output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * num_inputs * D;
  if (!total) return output;
  int threads_per_block = 256;
  int num_blocks = (total + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [&]<typename T>() {
        auto read = ReadInputs<T>(inputs);
        AsyncDeviceBuffer<const T *> device_input_ptrs(
            static_cast<size_t>(num_inputs), stream);
        CUDA_CHECK(cudaMemcpyAsync(device_input_ptrs.data, read.pointers.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        WriteOutput(*output, [&](void *ptr) {
          StackForwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
              device_input_ptrs.data, static_cast<T *>(ptr), N, D, num_inputs);
        });
      },
      "CUDA StackForward");

  return output;
}

template <typename T>
__global__ void StackBackwardKernel(const T *grad_output, T **grad_inputs,
                                    int64_t N, int64_t D, int64_t num_inputs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = N * num_inputs * D;

  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t s = (idx / D) % num_inputs;
  int64_t n = idx / (D * num_inputs);

  if (s < num_inputs) {
    grad_inputs[s][n * D + d] = grad_output[idx];
  }
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output) {
  if (dim < 0) {
    dim += input_dims.size() + 1;
  }
  const int64_t num_inputs = grad_output->Dims()[dim];
  std::vector<int64_t> base_dims = grad_output->Dims();
  base_dims.erase(base_dims.begin() + dim);

  auto dtype = grad_output->Dtype();
  std::vector<std::shared_ptr<Tensor>> grads;
  for (int i = 0; i < num_inputs; ++i) {
    auto t =
        std::make_shared<Tensor>(base_dims, dtype, grad_output->GetDevice());
    // StackBackwardKernel writes every element of every grad tensor exactly
    // once; no Fill is needed.
    grads.push_back(t);
  }

  int64_t N = std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1LL,
                              std::multiplies<int64_t>());
  int64_t D = std::accumulate(input_dims.begin() + dim, input_dims.end(), 1LL,
                              std::multiplies<int64_t>());

  auto device = grad_output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * num_inputs * D;
  if (!total) return grads;
  int threads_per_block = 256;
  int num_blocks = (total + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto read = ReadDense(grad_output.get());
        auto write = WriteOutputs<T>(grads);
        AsyncDeviceBuffer<T *> device_ptrs(static_cast<size_t>(num_inputs),
                                           stream);
        CUDA_CHECK(cudaMemcpyAsync(device_ptrs.data, write.pointers.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        StackBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(read.data), device_ptrs.data, N, D,
            num_inputs);
      },
      "CUDA StackBackward");

  return grads;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_STACK_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_STACK_KERNEL(StackForward)
REGISTER_CUDA_STACK_KERNEL(StackBackward)

#undef REGISTER_CUDA_STACK_KERNEL
