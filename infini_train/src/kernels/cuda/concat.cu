#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train::kernels::cuda {
__device__ __forceinline__ int64_t UpperBoundI64(const int64_t *offsets,
                                                 int64_t n_plus_1, int64_t x) {
  // Return the largest s so that offsets[s] <= x
  // offsets[0] = 0, offsets is monotonically increasing
  // len(offsets) = num_inputs + 1
  int64_t l = 0, r = n_plus_1;  // start search in [0, n+1)
  while (l < r) {
    int64_t m = l + ((r - l) >> 1);
    if (offsets[m] <= x) {
      l = m + 1;
    } else {
      r = m;
    }
  }
  return l - 1;
}

template <typename T>
__global__ void ConcatForwardKernel(const T **inputs, T *output,
                                    const int64_t *offsets, int64_t N,
                                    int64_t D, int64_t num_inputs,
                                    int64_t K_total) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = N * K_total * D;
  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t k = (idx / D) % K_total;
  int64_t n = idx / (D * K_total);

  // find the largest s so that offsets[s] <= k < offsets[s+1]
  int64_t s = UpperBoundI64(offsets, num_inputs + 1, k);
  int64_t k_local = k - offsets[s];
  int64_t Ki = offsets[s + 1] - offsets[s];

  const T *input = inputs[s];
  output[idx] = input[n * (Ki * D) + k_local * D + d];
}

namespace {
struct ConcatOperand {
  const void *data = nullptr;
  int64_t extent = 0;
  CudaUnaryLayout layout{};
};

template <typename Word, typename Index>
__global__ void ConcatSmallKernel(
    const INFINITRAIN_GRID_CONSTANT ConcatOperand first,
    const INFINITRAIN_GRID_CONSTANT ConcatOperand second,
    const INFINITRAIN_GRID_CONSTANT ConcatOperand third, Word *out, Index total,
    Index width, Index inner) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const Index idx = static_cast<Index>(i);
    const Index row = idx / inner;
    const Index col = idx - row * inner;
    const Index outer = row / width;
    Index axis = row - outer * width;
    const ConcatOperand *operand = &first;
    if (axis >= static_cast<Index>(first.extent)) {
      axis -= static_cast<Index>(first.extent);
      operand = &second;
      if (axis >= static_cast<Index>(second.extent)) {
        axis -= static_cast<Index>(second.extent);
        operand = &third;
      }
    }
    const Index logical =
        (outer * static_cast<Index>(operand->extent) + axis) * inner + col;
    const auto &layout = operand->layout;
    const int64_t offset =
        layout.ndim ? CudaOffset(logical, layout.ndim, layout.out_strides,
                                 layout.in_strides)
                    : static_cast<int64_t>(logical);
    out[i] = static_cast<const Word *>(operand->data)[offset];
  }
}

template <typename Word>
bool LaunchSmallConcat(const ConcatOperand (&inputs)[3], void *out,
                       size_t item_bytes, int64_t total, int64_t width,
                       int64_t inner, cudaStream_t stream) {
  if (sizeof(Word) < item_bytes ||
      reinterpret_cast<uintptr_t>(out) % sizeof(Word))
    return false;
  const int64_t lanes = static_cast<int64_t>(sizeof(Word) / item_bytes);
  if (inner % lanes || (lanes > 1 && inner < 4)) return false;
  ConcatOperand operands[3];
  for (int i = 0; i < 3; ++i) {
    operands[i] = inputs[i];
    if (lanes == 1 || !operands[i].extent) continue;
    if (reinterpret_cast<uintptr_t>(operands[i].data) % sizeof(Word))
      return false;
    auto &layout = operands[i].layout;
    if (!layout.ndim) continue;
    const int last = layout.ndim - 1;
    if (layout.in_strides[last] != 1 || layout.dims[last] % lanes) return false;
    layout.dims[last] /= lanes;
    for (int d = 0; d < last; ++d) {
      if (layout.in_strides[d] % lanes) return false;
      layout.in_strides[d] /= lanes;
      layout.out_strides[d] /= lanes;
    }
  }
  total /= lanes;
  inner /= lanes;
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<int64_t>(CEIL_DIV(total, kThreads), 65535));
  auto launch = [&]<typename Index>() {
    ConcatSmallKernel<<<blocks, kThreads, 0, stream>>>(
        operands[0], operands[1], operands[2], static_cast<Word *>(out),
        static_cast<Index>(total), static_cast<Index>(width),
        static_cast<Index>(inner));
    CUDA_CHECK(cudaGetLastError());
  };
  if (total <= UINT32_MAX) {
    launch.template operator()<uint32_t>();
  } else {
    launch.template operator()<size_t>();
  }
  return true;
}
}  // namespace

std::shared_ptr<Tensor> ConcatForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  CHECK(!inputs.empty());

  const auto &base_dims = inputs[0]->Dims();
  auto dtype = inputs[0]->Dtype();
  auto device = inputs[0]->GetDevice();

  if (dim < 0) {
    dim += static_cast<int64_t>(base_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(base_dims.size()));

  // Check shape requirements and save length along dim
  std::vector<int64_t> out_dims = base_dims;
  int64_t total_dim = 0;
  for (const auto &t : inputs) {
    CHECK(t->Dtype() == dtype && t->GetDevice() == device);
    CHECK_EQ(t->Dims().size(), base_dims.size());
    for (size_t ax = 0; ax < base_dims.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(t->Dims()[ax], base_dims[ax])
          << "All non-concat dims must match";
    }
    if (t->Dims()[dim] > std::numeric_limits<int64_t>::max() - total_dim) {
      throw std::overflow_error("Concat dimension exceeds int64");
    }
    total_dim += t->Dims()[dim];
  }
  out_dims[dim] = total_dim;

  const int64_t total = layout::Numel(out_dims);
  const auto make_output = [&] {
    return std::make_shared<Tensor>(out_dims, dtype, device);
  };
  if (!total) return make_output();

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    1LL, std::multiplies<int64_t>());
  const int64_t D =
      std::accumulate(base_dims.begin() + dim + 1, base_dims.end(), 1LL,
                      std::multiplies<int64_t>());
  const int64_t num_inputs = static_cast<int64_t>(inputs.size());
  const int64_t K_total = out_dims[dim];

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  if (inputs.size() <= 3) {
    auto output = make_output();
    ConcatOperand operands[3];
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto &input = inputs[i];
      operands[i].data = input->DataPtr();
      operands[i].extent = input->Dims()[dim];
      if (!input->IsContiguous())
        operands[i].layout =
            MakeCudaUnaryLayout(input->Dims(), input->Strides());
    }
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES,
                                 INFINI_LOGICAL_TYPES>(
        dtype,
        [&]<typename T>() {
          auto try_width = [&]<typename Word>() {
            return LaunchSmallConcat<Word>(operands, output->DataPtr(),
                                           sizeof(T), total, K_total, D,
                                           stream);
          };
          if (try_width.template operator()<uint4>() ||
              try_width.template operator()<uint2>() ||
              try_width.template operator()<uint32_t>())
            return;
          CHECK(try_width.template operator()<T>());
        },
        "CUDA ConcatForward");
    return output;
  }
  if (std::any_of(inputs.begin(), inputs.end(),
                  [](const auto &t) { return !t->IsContiguous(); })) {
    auto output = make_output();
    size_t start = 0;
    for (const auto &input : inputs) {
      if (input->NumElements())
        TensorAccess::Alias(*output, input->Dims(), output->Strides(),
                            RelativeElementOffset{start * D})
            ->CopyFrom(*input);
      start += input->Dims()[dim];
    }
    return output;
  }

  int threads_per_block = 256;
  int num_blocks =
      CheckedGridBlocks(total, threads_per_block, "CUDA Concat blocks");
  auto output = make_output();

  // offsets records the sum of Ks
  // offsets[i] = sum_{j < i} K_j
  std::vector<int64_t> host_offsets(num_inputs + 1, 0);
  for (int64_t i = 0; i < num_inputs; ++i) {
    host_offsets[i + 1] = host_offsets[i] + inputs[i]->Dims()[dim];
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dtype,
      [=, &inputs, &host_offsets]<typename T>() {
        std::vector<const T *> host_input_ptrs;
        host_input_ptrs.reserve(inputs.size());
        for (const auto &t : inputs) {
          host_input_ptrs.push_back(static_cast<const T *>(t->DataPtr()));
        }

        const T **device_input_ptrs = nullptr;
        int64_t *device_offsets = nullptr;

        CUDA_CHECK(cudaMallocAsync(&device_input_ptrs, sizeof(T *) * num_inputs,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(device_input_ptrs, host_input_ptrs.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaMallocAsync(&device_offsets,
                                   sizeof(int64_t) * (num_inputs + 1), stream));
        CUDA_CHECK(cudaMemcpyAsync(device_offsets, host_offsets.data(),
                                   sizeof(int64_t) * (num_inputs + 1),
                                   cudaMemcpyHostToDevice, stream));

        ConcatForwardKernel<T><<<num_blocks, threads_per_block, 0, stream>>>(
            device_input_ptrs, static_cast<T *>(output->DataPtr()),
            device_offsets, N, D, num_inputs, K_total);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaFreeAsync(device_input_ptrs, stream));
        CUDA_CHECK(cudaFreeAsync(device_offsets, stream));
      },
      "CUDA ConcatForward");

  return output;
}

template <typename T>
__global__ void ConcatBackwardKernel(const T *grad_output, T **grad_inputs,
                                     const int64_t *offsets, int64_t N,
                                     int64_t D, int64_t num_inputs,
                                     int64_t K_total) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = N * K_total * D;
  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t k = (idx / D) % K_total;
  int64_t n = idx / (D * K_total);

  int64_t s = UpperBoundI64(offsets, num_inputs + 1, k);
  int64_t k_local = k - offsets[s];
  int64_t Ki = offsets[s + 1] - offsets[s];

  T *gi = grad_inputs[s];
  gi[n * (Ki * D) + k_local * D + d] = grad_output[idx];
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<std::vector<int64_t>> &input_dims_list, int64_t dim) {
  CHECK(!input_dims_list.empty());

  auto dtype = grad_output->Dtype();
  const auto &output_dims = grad_output->Dims();
  if (dim < 0) {
    dim += static_cast<int64_t>(output_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(output_dims.size()));

  const auto &base_rank = input_dims_list[0].size();
  std::vector<int64_t> Ks;
  Ks.reserve(input_dims_list.size());
  for (const auto &dvec : input_dims_list) {
    CHECK_EQ(dvec.size(), base_rank);
    for (size_t ax = 0; ax < dvec.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(dvec[ax], input_dims_list[0][ax]);
    }
    Ks.push_back(dvec[dim]);
  }

  auto device = grad_output->GetDevice();
  const int64_t total = grad_output->NumElements();
  int threads_per_block = 256;
  int num_blocks =
      CheckedGridBlocks(total, threads_per_block, "CUDA Concat blocks");

  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(input_dims_list.size());
  for (const auto &dvec : input_dims_list) {
    auto t = std::make_shared<Tensor>(dvec, dtype, device);
    // ConcatBackwardKernel maps every grad_output element to exactly one grad
    // tensor element; no Fill is needed.
    grads.push_back(t);
  }
  if (!total) return grads;

  const int64_t N = std::accumulate(input_dims_list[0].begin(),
                                    input_dims_list[0].begin() + dim, 1LL,
                                    std::multiplies<int64_t>());
  const int64_t D = std::accumulate(input_dims_list[0].begin() + dim + 1,
                                    input_dims_list[0].end(), 1LL,
                                    std::multiplies<int64_t>());
  const int64_t num_inputs = static_cast<int64_t>(input_dims_list.size());
  const int64_t K_total = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});

  std::vector<int64_t> host_offsets(num_inputs + 1, 0);
  for (int64_t i = 0; i < num_inputs; ++i) {
    host_offsets[i + 1] = host_offsets[i] + Ks[i];
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dtype,
      [=, &grads, &host_offsets]<typename T>() {
        std::vector<T *> host_ptrs;
        host_ptrs.reserve(grads.size());
        for (auto &t : grads) {
          host_ptrs.push_back(static_cast<T *>(t->DataPtr()));
        }

        T **device_ptrs = nullptr;
        int64_t *device_offsets = nullptr;

        CUDA_CHECK(
            cudaMallocAsync(&device_ptrs, sizeof(T *) * num_inputs, stream));
        CUDA_CHECK(cudaMemcpyAsync(device_ptrs, host_ptrs.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaMallocAsync(&device_offsets,
                                   sizeof(int64_t) * (num_inputs + 1), stream));
        CUDA_CHECK(cudaMemcpyAsync(device_offsets, host_offsets.data(),
                                   sizeof(int64_t) * (num_inputs + 1),
                                   cudaMemcpyHostToDevice, stream));

        ConcatBackwardKernel<T><<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()), device_ptrs,
            device_offsets, N, D, num_inputs, K_total);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaFreeAsync(device_ptrs, stream));
        CUDA_CHECK(cudaFreeAsync(device_offsets, stream));
      },
      "CUDA ConcatBackward");

  return grads;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONCAT_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  ConcatForward,
                                  infini_train::kernels::cuda::ConcatForward,
                                  true, false)
REGISTER_CUDA_CONCAT_KERNEL(ConcatBackward)

#undef REGISTER_CUDA_CONCAT_KERNEL
