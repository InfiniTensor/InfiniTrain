#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/strided_index.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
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
    const std::vector<std::shared_ptr<Tensor>> &inputs_raw, int64_t dim) {
  // Kernel 按线性下标读写，非连续输入先物化（回退路径，Feedback 会记录）
  std::vector<std::shared_ptr<Tensor>> inputs;
  inputs.reserve(inputs_raw.size());
  for (const auto &input_raw : inputs_raw) {
    inputs.push_back(input_raw->ContiguousForOp("StackForward"));
  }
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

template <typename T>
__global__ void StackBackwardKernel(const T *grad_output, T **grad_inputs,
                                    int64_t N, int64_t D, int64_t num_inputs) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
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

// Two outputs can be passed directly, without allocating a device pointer
// table. Each thread reads the pair from the original strided gradient.
template <typename T>
__global__ void UnstackPairKernel(const T *src, T *left, T *right,
                                  common::cuda::StridedMeta meta,
                                  int64_t pair_stride, int64_t count) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    const auto offset = common::cuda::StridedOffset(idx, meta);
    left[idx] = src[offset];
    right[idx] = src[offset + pair_stride];
  }
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output_raw) {
  if (dim < 0) {
    dim += input_dims.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, input_dims.size());
  const int64_t num_inputs = grad_output_raw->Dims()[dim];
  const bool strided_pair = num_inputs == 2 &&
                            !grad_output_raw->IsContiguous() &&
                            input_dims.size() <= common::cuda::kMaxStridedDims;
  const auto grad_output =
      strided_pair ? grad_output_raw
                   : grad_output_raw->ContiguousForOp("StackBackward");
  std::vector<int64_t> base_dims = grad_output->Dims();
  base_dims.erase(base_dims.begin() + dim);
  CHECK(base_dims == input_dims);

  auto dtype = grad_output->Dtype();
  std::vector<std::shared_ptr<Tensor>> grads;
  for (int i = 0; i < num_inputs; ++i) {
    auto t =
        std::make_shared<Tensor>(base_dims, dtype, grad_output->GetDevice());
    // StackBackwardKernel writes every element of every grad tensor exactly
    // once; no Fill is needed.
    grads.push_back(t);
  }

  int64_t N = std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                              std::multiplies<int64_t>());
  int64_t D = std::accumulate(input_dims.begin() + dim, input_dims.end(), 1,
                              std::multiplies<int64_t>());

  auto device = grad_output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * num_inputs * D;
  if (total == 0) {
    return grads;
  }
  if (strided_pair) {
    feedback::StrideFeedback::Instance().Record(
        "StackBackward", feedback::StrideSupport::kNative);
    auto strides = grad_output->Strides();
    const auto pair_stride = strides[dim];
    strides.erase(strides.begin() + dim);
    const auto meta = common::cuda::MakeStridedMeta(base_dims, strides);
    const int64_t count = total / 2;
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          UnstackPairKernel<<<(count + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grads[0]->DataPtr()),
              static_cast<T *>(grads[1]->DataPtr()), meta, pair_stride, count);
        },
        "CUDA StackBackward pair");
    CUDA_CHECK(cudaGetLastError());
    return grads;
  }
  int threads_per_block = 256;
  int num_blocks = (total + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        std::vector<T *> host_ptrs;
        for (auto &t : grads) {
          host_ptrs.push_back(static_cast<T *>(t->DataPtr()));
        }

        T **device_ptrs;
        cudaMallocAsync(&device_ptrs, sizeof(T *) * num_inputs, stream);
        cudaMemcpyAsync(device_ptrs, host_ptrs.data(), sizeof(T *) * num_inputs,
                        cudaMemcpyHostToDevice, stream);

        StackBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()), device_ptrs, N, D,
            num_inputs);

        cudaFreeAsync(device_ptrs, stream);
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
