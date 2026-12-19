#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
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

namespace {

constexpr int kMaxFastStackInputs = 4;

template <typename T>
struct StackSmallParams {
  const T *inputs[kMaxFastStackInputs] = {};
  int num_inputs = 0;
};

// Vectorized 128-bit interleave for Stack({a, b}, -1) on 2-byte types
// (BF16/FP16), e.g., RoPE output packing: 2x uint4 loads -> 2x uint4 stores.
__global__ void Stack2InterleaveU16Vec8Kernel(const uint4 *__restrict__ in0,
                                              const uint4 *__restrict__ in1,
                                              uint4 *__restrict__ out,
                                              int64_t num_vecs) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += grid_stride) {
    const uint4 a = in0[v];
    const uint4 b = in1[v];
    uint4 lo;
    uint4 hi;
    lo.x = (a.x & 0xFFFFu) | ((b.x & 0xFFFFu) << 16);
    lo.y = (a.x >> 16) | (b.x & 0xFFFF0000u);
    lo.z = (a.y & 0xFFFFu) | ((b.y & 0xFFFFu) << 16);
    lo.w = (a.y >> 16) | (b.y & 0xFFFF0000u);
    hi.x = (a.z & 0xFFFFu) | ((b.z & 0xFFFFu) << 16);
    hi.y = (a.z >> 16) | (b.z & 0xFFFF0000u);
    hi.z = (a.w & 0xFFFFu) | ((b.w & 0xFFFFu) << 16);
    hi.w = (a.w >> 16) | (b.w & 0xFFFF0000u);
    out[2 * v] = lo;
    out[2 * v + 1] = hi;
  }
}

// Vectorized 128-bit interleave for Stack({a, b}, -1) on 4-byte types (FP32).
__global__ void Stack2InterleaveU32Vec4Kernel(const uint4 *__restrict__ in0,
                                              const uint4 *__restrict__ in1,
                                              uint4 *__restrict__ out,
                                              int64_t num_vecs) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += grid_stride) {
    const uint4 a = in0[v];
    const uint4 b = in1[v];
    out[2 * v] = make_uint4(a.x, b.x, a.y, b.y);
    out[2 * v + 1] = make_uint4(a.z, b.z, a.w, b.w);
  }
}

template <typename T>
__global__ void StackSmallFastKernel(StackSmallParams<T> params,
                                     T *__restrict__ output, int64_t N,
                                     int64_t D) {
  const int64_t total = N * params.num_inputs * D;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t d = idx % D;
    const int64_t t = idx / D;
    const int64_t s = t % params.num_inputs;
    const int64_t n = t / params.num_inputs;
    output[idx] = params.inputs[s][n * D + d];
  }
}

}  // namespace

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
  const int64_t num_inputs = static_cast<int64_t>(inputs.size());
  const int64_t total = N * num_inputs * D;
  if (total == 0) {
    return output;
  }

  auto device = output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreads = 256;
  if (num_inputs == 2 && D == 1) {
    const size_t elem_size = kDataTypeToSize.at(dtype);
    const bool aligned =
        (reinterpret_cast<uintptr_t>(inputs[0]->DataPtr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(inputs[1]->DataPtr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0);
    if (aligned && elem_size == 2 && (N % 8 == 0)) {
      const int64_t num_vecs = N / 8;
      const int num_blocks = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(num_vecs, kThreads), 65535));
      Stack2InterleaveU16Vec8Kernel<<<num_blocks, kThreads, 0, stream>>>(
          static_cast<const uint4 *>(inputs[0]->DataPtr()),
          static_cast<const uint4 *>(inputs[1]->DataPtr()),
          static_cast<uint4 *>(output->DataPtr()), num_vecs);
      return output;
    }
    if (aligned && elem_size == 4 && (N % 4 == 0)) {
      const int64_t num_vecs = N / 4;
      const int num_blocks = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(num_vecs, kThreads), 65535));
      Stack2InterleaveU32Vec4Kernel<<<num_blocks, kThreads, 0, stream>>>(
          static_cast<const uint4 *>(inputs[0]->DataPtr()),
          static_cast<const uint4 *>(inputs[1]->DataPtr()),
          static_cast<uint4 *>(output->DataPtr()), num_vecs);
      return output;
    }
  }

  if (num_inputs <= kMaxFastStackInputs) {
    const int num_blocks =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(total, kThreads), 65535));
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=, &inputs]<typename T>() {
          StackSmallParams<T> params;
          params.num_inputs = static_cast<int>(num_inputs);
          for (int64_t i = 0; i < num_inputs; ++i) {
            params.inputs[i] = static_cast<const T *>(inputs[i]->DataPtr());
          }
          StackSmallFastKernel<T><<<num_blocks, kThreads, 0, stream>>>(
              params, static_cast<T *>(output->DataPtr()), N, D);
        },
        "CUDA StackForward");
    return output;
  }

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
