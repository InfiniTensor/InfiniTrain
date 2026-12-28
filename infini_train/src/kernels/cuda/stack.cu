#include <algorithm>
#include <cstdint>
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
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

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

// Pass short lists as kernel parameters. Each output still owns its
// allocation, so writing one gradient cannot mutate the other gradients.
template <typename T>
struct StackDestinations {
  static constexpr int kInline = 8;
  T *outputs[kInline]{};
  T **external = nullptr;
};

template <typename T>
__global__ void StackBackwardKernel(const T *grad_output,
                                    StackDestinations<T> targets, int64_t total,
                                    int64_t inner, int64_t parts,
                                    StridedLayout source) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const auto row = idx / inner;
    const auto s = row % parts;
    auto *out = targets.external ? targets.external[s] : targets.outputs[s];
    out[(row / parts) * inner + idx % inner] = grad_output[source.Offset(idx)];
  }
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto rank = static_cast<int64_t>(input_dims.size()) + 1;
  CHECK_EQ(grad_output->Dims().size(), input_dims.size() + 1);
  if (dim < 0) {
    dim += rank;
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, rank);
  const int64_t num_inputs = grad_output->Dims()[dim];
  std::vector<int64_t> base_dims = grad_output->Dims();
  base_dims.erase(base_dims.begin() + dim);
  CHECK(base_dims == input_dims);

  auto dtype = grad_output->Dtype();
  std::vector<std::shared_ptr<Tensor>> grads;
  for (int64_t i = 0; i < num_inputs; ++i) {
    auto t =
        std::make_shared<Tensor>(base_dims, dtype, grad_output->GetDevice());
    // StackBackwardKernel writes every element of every grad tensor exactly
    // once; no Fill is needed.
    grads.push_back(t);
  }

  const int64_t total = grad_output->NumElements();
  if (total == 0) {
    return grads;
  }
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim, input_dims.end(), int64_t{1},
                      std::multiplies<int64_t>());
  const auto source = DescribeLayout(grad_output);

  auto device = grad_output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int threads_per_block = 256;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>(65535, 1 + (total - 1) / threads_per_block));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        StackDestinations<T> targets;
        std::vector<T *> host_ptrs;
        if (num_inputs <= StackDestinations<T>::kInline) {
          for (int64_t i = 0; i < num_inputs; ++i) {
            targets.outputs[i] = static_cast<T *>(grads[i]->DataPtr());
          }
        } else {
          for (const auto &t : grads) {
            host_ptrs.push_back(static_cast<T *>(t->DataPtr()));
          }
          const auto bytes = sizeof(T *) * num_inputs;
          CUDA_CHECK(cudaMallocAsync(&targets.external, bytes, stream));
          CUDA_CHECK(cudaMemcpyAsync(targets.external, host_ptrs.data(), bytes,
                                     cudaMemcpyHostToDevice, stream));
        }
        StackBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()), targets, total,
            inner, num_inputs, source);
        CUDA_CHECK(cudaGetLastError());
        if (targets.external) {
          CUDA_CHECK(cudaFreeAsync(targets.external, stream));
        }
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
