#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

// Specialized 2-input D==1 kernel (matches RoPE Stack({left, right}, -1)):
// avoids device pointer-array allocation, avoids dynamic-indexed struct spill
// to local memory, and writes both interleaved elements per thread.
template <typename T>
__global__ void StackForward2Inner1Kernel(const T *__restrict__ in0,
                                          const T *__restrict__ in1,
                                          T *__restrict__ output, int64_t N) {
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) {
    return;
  }
  const T v0 = in0[n];
  const T v1 = in1[n];
  output[n * 2] = v0;
  output[n * 2 + 1] = v1;
}

template <typename T>
__global__ void StackForward2Kernel(const T *__restrict__ in0,
                                    const T *__restrict__ in1,
                                    T *__restrict__ output, int64_t N,
                                    int64_t D, FastDivmod32 div_d,
                                    bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = N * 2 * D;
  if (idx >= total) {
    return;
  }
  int64_t n = 0;
  int64_t s = 0;
  int64_t d = 0;
  if (use_fast) {
    uint32_t d_u = 0;
    const uint32_t q = div_d.Divmod(static_cast<uint32_t>(idx), d_u);
    d = d_u;
    s = q & 1u;
    n = q >> 1;
  } else {
    d = idx % D;
    const int64_t q = idx / D;
    s = q & 1;
    n = q >> 1;
  }
  const T *src = (s == 0) ? in0 : in1;
  output[idx] = src[n * D + d];
}

template <typename T>
__global__ void StackBackward2Inner1PairKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad0,
    T *__restrict__ grad1, int64_t N, StridedIndex pair_layout,
    int64_t last_stride) {
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) {
    return;
  }
  const int64_t base = pair_layout.Offset(n);
  grad0[n] = grad_output[base];
  grad1[n] = grad_output[base + last_stride];
}

template <typename T>
__global__ void StackBackward2Inner1Kernel(const T *__restrict__ grad_output,
                                           T *__restrict__ grad0,
                                           T *__restrict__ grad1, int64_t N,
                                           StridedIndex layout) {
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) {
    return;
  }
  grad0[n] = grad_output[layout.Offset(n * 2)];
  grad1[n] = grad_output[layout.Offset(n * 2 + 1)];
}

template <typename T>
__global__ void StackBackward2Kernel(const T *__restrict__ grad_output,
                                     T *__restrict__ grad0,
                                     T *__restrict__ grad1, int64_t N,
                                     int64_t D, StridedIndex layout,
                                     FastDivmod32 div_d, bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = N * 2 * D;
  if (idx >= total) {
    return;
  }
  int64_t n = 0;
  int64_t s = 0;
  int64_t d = 0;
  if (use_fast) {
    uint32_t d_u = 0;
    const uint32_t q = div_d.Divmod(static_cast<uint32_t>(idx), d_u);
    d = d_u;
    s = q & 1u;
    n = q >> 1;
  } else {
    d = idx % D;
    const int64_t q = idx / D;
    s = q & 1;
    n = q >> 1;
  }
  T *dst = (s == 0) ? grad0 : grad1;
  dst[n * D + d] = grad_output[layout.Offset(idx)];
}

// When stacking 2 tensors along the innermost axis (D == 1), check whether
// logical pairs (2*n, 2*n + 1) sit at constant stride `last_stride` apart so
// each thread only evaluates StridedIndex::Offset ONCE per pair.
bool TryBuildPairLayout(const StridedIndex &layout, StridedIndex *pair_layout,
                        int64_t *last_stride) {
  if (layout.rank == 0) {
    *pair_layout = StridedIndex{};
    pair_layout->rank = 1;
    pair_layout->sizes[0] = 1;
    pair_layout->strides[0] = 2;
    pair_layout->use_fast_divmod = true;
    pair_layout->divmod[0].Init(1);
    *last_stride = 1;
    return true;
  }
  const int last = layout.rank - 1;
  if ((layout.sizes[last] & 1) != 0) {
    return false;
  }
  *last_stride = layout.strides[last];
  *pair_layout = layout;
  const int64_t half = layout.sizes[last] / 2;
  if (half == 1) {
    --pair_layout->rank;
  } else {
    pair_layout->sizes[last] = half;
    pair_layout->strides[last] = layout.strides[last] * 2;
    if (pair_layout->use_fast_divmod) {
      pair_layout->divmod[last].Init(static_cast<uint32_t>(half));
    }
  }
  return true;
}

}  // namespace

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
    dim += static_cast<int64_t>(base_dims.size()) + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, static_cast<int64_t>(base_dims.size()));
  for (const auto &input : inputs) {
    CHECK(input->Dims() == base_dims);
    CHECK(input->Dtype() == dtype)
        << "StackForward inputs must have the same dtype";
  }

  std::vector<int64_t> out_dims = base_dims;
  out_dims.insert(out_dims.begin() + dim, static_cast<int64_t>(inputs.size()));
  auto output =
      std::make_shared<Tensor>(out_dims, dtype, inputs[0]->GetDevice());

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    int64_t{1}, std::multiplies<int64_t>());
  const int64_t D = std::accumulate(base_dims.begin() + dim, base_dims.end(),
                                    int64_t{1}, std::multiplies<int64_t>());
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

  constexpr int kThreadsPerBlock = 256;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float> ||
                      std::is_same_v<T, nv_bfloat16> ||
                      std::is_same_v<T, half>) {
          if (num_inputs == 2) {
            const auto *in0 = static_cast<const T *>(inputs[0]->DataPtr());
            const auto *in1 = static_cast<const T *>(inputs[1]->DataPtr());
            auto *out_ptr = static_cast<T *>(output->DataPtr());
            if (D == 1) {
              const int num_blocks = static_cast<int>(
                  (N + kThreadsPerBlock - 1) / kThreadsPerBlock);
              StackForward2Inner1Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                          stream>>>(in0, in1, out_ptr, N);
              return;
            }
            const bool use_fast =
                total <= std::numeric_limits<uint32_t>::max() &&
                D <= std::numeric_limits<uint32_t>::max();
            FastDivmod32 div_d;
            if (use_fast) {
              div_d.Init(static_cast<uint32_t>(D));
            }
            const int num_blocks = static_cast<int>(
                (total + kThreadsPerBlock - 1) / kThreadsPerBlock);
            StackForward2Kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                in0, in1, out_ptr, N, D, div_d, use_fast);
            return;
          }
        }

        const int num_blocks =
            static_cast<int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        std::vector<const T *> host_input_ptrs;
        host_input_ptrs.reserve(inputs.size());
        for (const auto &t : inputs) {
          host_input_ptrs.push_back(static_cast<const T *>(t->DataPtr()));
        }

        const T **device_input_ptrs = nullptr;
        cudaMallocAsync(&device_input_ptrs, sizeof(T *) * num_inputs, stream);
        cudaMemcpyAsync(device_input_ptrs, host_input_ptrs.data(),
                        sizeof(T *) * num_inputs, cudaMemcpyHostToDevice,
                        stream);

        StackForwardKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            device_input_ptrs, static_cast<T *>(output->DataPtr()), N, D,
            num_inputs);

        cudaFreeAsync(device_input_ptrs, stream);
      },
      "CUDA StackForward");

  return output;
}

template <typename T>
__global__ void StackBackwardKernel(const T *grad_output, T **grad_inputs,
                                    int64_t N, int64_t D, int64_t num_inputs,
                                    StridedIndex layout) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = N * num_inputs * D;

  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t s = (idx / D) % num_inputs;
  int64_t n = idx / (D * num_inputs);

  if (s < num_inputs) {
    grad_inputs[s][n * D + d] = grad_output[layout.Offset(idx)];
  }
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output) {
  if (dim < 0) {
    dim += static_cast<int64_t>(input_dims.size()) + 1;
  }
  const int64_t num_inputs = grad_output->Dims()[dim];
  std::vector<int64_t> base_dims = grad_output->Dims();
  base_dims.erase(base_dims.begin() + dim);

  auto dtype = grad_output->Dtype();
  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(static_cast<size_t>(num_inputs));
  for (int64_t i = 0; i < num_inputs; ++i) {
    auto t =
        std::make_shared<Tensor>(base_dims, dtype, grad_output->GetDevice());
    grads.push_back(t);
  }

  int64_t N = std::accumulate(input_dims.begin(), input_dims.begin() + dim,
                              int64_t{1}, std::multiplies<int64_t>());
  int64_t D = std::accumulate(input_dims.begin() + dim, input_dims.end(),
                              int64_t{1}, std::multiplies<int64_t>());

  auto device = grad_output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * num_inputs * D;
  if (total == 0) {
    return grads;
  }
  auto source = grad_output;
  const auto layout = PrepareStridedIndex(source, "StackBackward");
  constexpr int kThreadsPerBlock = 256;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float> ||
                      std::is_same_v<T, nv_bfloat16> ||
                      std::is_same_v<T, half>) {
          if (num_inputs == 2) {
            const auto *grad_ptr = static_cast<const T *>(source->DataPtr());
            auto *g0 = static_cast<T *>(grads[0]->DataPtr());
            auto *g1 = static_cast<T *>(grads[1]->DataPtr());
            if (D == 1) {
              const int num_blocks = static_cast<int>(
                  (N + kThreadsPerBlock - 1) / kThreadsPerBlock);
              StridedIndex pair_layout;
              int64_t last_stride = 1;
              if (TryBuildPairLayout(layout, &pair_layout, &last_stride)) {
                StackBackward2Inner1PairKernel<<<num_blocks, kThreadsPerBlock,
                                                 0, stream>>>(
                    grad_ptr, g0, g1, N, pair_layout, last_stride);
              } else {
                StackBackward2Inner1Kernel<<<num_blocks, kThreadsPerBlock, 0,
                                             stream>>>(grad_ptr, g0, g1, N,
                                                       layout);
              }
              return;
            }
            const bool use_fast =
                total <= std::numeric_limits<uint32_t>::max() &&
                D <= std::numeric_limits<uint32_t>::max();
            FastDivmod32 div_d;
            if (use_fast) {
              div_d.Init(static_cast<uint32_t>(D));
            }
            const int num_blocks = static_cast<int>(
                (total + kThreadsPerBlock - 1) / kThreadsPerBlock);
            StackBackward2Kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                grad_ptr, g0, g1, N, D, layout, div_d, use_fast);
            return;
          }
        }

        const int num_blocks =
            static_cast<int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        std::vector<T *> host_ptrs;
        host_ptrs.reserve(grads.size());
        for (const auto &t : grads) {
          host_ptrs.push_back(static_cast<T *>(t->DataPtr()));
        }

        T **device_ptrs = nullptr;
        cudaMallocAsync(&device_ptrs, sizeof(T *) * num_inputs, stream);
        cudaMemcpyAsync(device_ptrs, host_ptrs.data(), sizeof(T *) * num_inputs,
                        cudaMemcpyHostToDevice, stream);

        StackBackwardKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            static_cast<const T *>(source->DataPtr()), device_ptrs, N, D,
            num_inputs, layout);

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
