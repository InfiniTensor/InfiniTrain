#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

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
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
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

// Small complete partitions (e.g. two rotary halves or packed projections)
// need no device pointer table or binary search over offsets.
template <typename T>
__global__ void ConcatRowsKernel(const T *a, const T *b, const T *c, T *out,
                                 int64_t width_a, int64_t width_b,
                                 int64_t width_c, int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t width = width_a + width_b + width_c;
  const int64_t row = idx / width;
  const int64_t col = idx % width;
  if (col < width_a) {
    out[idx] = a[row * width_a + col];
  } else if (col < width_a + width_b) {
    out[idx] = b[row * width_b + col - width_a];
  } else {
    out[idx] = c[row * width_c + col - width_a - width_b];
  }
}

// Concatenate [batch, time, heads, channels] directly from each layout.
// DataPtr already includes the storage offset. Pass descriptors by value
// so the three-way path needs no temporary device table.
struct HeadBlock {
  const void *data;
  int64_t heads;
  int64_t batch_stride, time_stride, head_stride, channel_stride;
};

HeadBlock DescribeHeads(const Tensor &t) {
  const auto &s = t.Strides();
  return {t.DataPtr(), t.Dims()[2], s[0], s[1], s[2], s[3]};
}

// Each block reads a single head. Adjacent lanes follow channels and
// multiple rows share a block for narrow heads. Keep storage offsets 64-bit.
template <typename T>
__device__ __forceinline__ void CopyHead(HeadBlock src, T *out, int64_t batch,
                                         int64_t time, int64_t head,
                                         int64_t channels) {
  const auto *row = static_cast<const T *>(src.data) +
                    batch * src.batch_stride + time * src.time_stride +
                    head * src.head_stride;
  for (int64_t d = threadIdx.x; d < channels; d += blockDim.x) {
    out[d] = row[d * src.channel_stride];
  }
}

template <typename T>
__global__ void ConcatHeadsKernel(HeadBlock a, HeadBlock b, HeadBlock c, T *out,
                                  int64_t batches, int64_t time,
                                  int64_t channels) {
  const int64_t heads = a.heads + b.heads + c.heads;
  for (int64_t n = blockIdx.z; n < batches; n += gridDim.z) {
    for (int64_t h = blockIdx.y; h < heads; h += gridDim.y) {
      for (int64_t t =
               static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
           t < time; t += static_cast<int64_t>(gridDim.x) * blockDim.y) {
        T *dst = out + ((n * time + t) * heads + h) * channels;
        if (h < a.heads) {
          CopyHead(a, dst, n, t, h, channels);
        } else if (h < a.heads + b.heads) {
          CopyHead(b, dst, n, t, h - a.heads, channels);
        } else {
          CopyHead(c, dst, n, t, h - a.heads - b.heads, channels);
        }
      }
    }
  }
}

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
  std::vector<int64_t> Ks;
  Ks.reserve(inputs.size());
  for (const auto &t : inputs) {
    CHECK(t->Dtype() == dtype);
    CHECK(t->GetDevice() == device);
    CHECK_EQ(t->Dims().size(), base_dims.size());
    for (size_t ax = 0; ax < base_dims.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(t->Dims()[ax], base_dims[ax])
          << "All non-concat dims must match";
    }
    Ks.push_back(t->Dims()[dim]);
  }

  std::vector<int64_t> out_dims = base_dims;
  out_dims[dim] = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});
  auto output = std::make_shared<Tensor>(out_dims, dtype, device);

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    1LL, std::multiplies<int64_t>());
  const int64_t D =
      std::accumulate(base_dims.begin() + dim + 1, base_dims.end(), 1LL,
                      std::multiplies<int64_t>());
  const int64_t num_inputs = static_cast<int64_t>(inputs.size());
  const int64_t K_total = out_dims[dim];

  // offsets records the sum of Ks
  // offsets[i] = sum_{j < i} K_j
  std::vector<int64_t> host_offsets(num_inputs + 1, 0);
  for (int64_t i = 0; i < num_inputs; ++i) {
    host_offsets[i + 1] = host_offsets[i] + Ks[i];
  }

  const bool strided_heads =
      num_inputs == 3 && base_dims.size() == 4 && dim == 2 &&
      std::any_of(inputs.begin(), inputs.end(),
                  [](const auto &t) { return !t->IsContiguous(); });
  std::vector<std::shared_ptr<Tensor>> sources;
  sources.reserve(inputs.size());
  for (const auto &t : inputs) {
    if (strided_heads) {
      feedback::StrideFeedback::Instance().Record(
          "ConcatForward", feedback::StrideSupport::kNative, "strided heads");
      sources.push_back(t);
    } else {
      sources.push_back(t->ContiguousForOp("ConcatForward"));
    }
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * K_total * D;
  if (total == 0) {
    return output;
  }
  int threads_per_block = 256;
  int num_blocks =
      static_cast<int>((total + threads_per_block - 1) / threads_per_block);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=, &sources, &host_offsets]<typename T>() {
        if (strided_heads) {
          const int lanes =
              static_cast<int>(std::min<int64_t>(D, threads_per_block));
          const dim3 block(lanes, threads_per_block / lanes);
          const dim3 grid(
              std::min<int64_t>((base_dims[1] + block.y - 1) / block.y, 65535),
              std::min<int64_t>(K_total, 65535),
              std::min<int64_t>(base_dims[0], 65535));
          ConcatHeadsKernel<<<grid, block, 0, stream>>>(
              DescribeHeads(*sources[0]), DescribeHeads(*sources[1]),
              DescribeHeads(*sources[2]), static_cast<T *>(output->DataPtr()),
              base_dims[0], base_dims[1], D);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        if (num_inputs == 2 || num_inputs == 3) {
          const auto *third =
              num_inputs == 3 ? static_cast<const T *>(sources[2]->DataPtr())
                              : nullptr;
          ConcatRowsKernel<<<num_blocks, threads_per_block, 0, stream>>>(
              static_cast<const T *>(sources[0]->DataPtr()),
              static_cast<const T *>(sources[1]->DataPtr()), third,
              static_cast<T *>(output->DataPtr()), Ks[0] * D, Ks[1] * D,
              num_inputs == 3 ? Ks[2] * D : 0, total);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        std::vector<const T *> host_input_ptrs;
        host_input_ptrs.reserve(sources.size());
        for (const auto &t : sources) {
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
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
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

  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(input_dims_list.size());
  for (const auto &dvec : input_dims_list) {
    auto t = std::make_shared<Tensor>(dvec, dtype, device);
    // ConcatBackwardKernel maps every grad_output element to exactly one grad
    // tensor element; no Fill is needed.
    grads.push_back(t);
  }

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

  // kernel 以连续布局读取 grad_output，视图梯度先整理成连续副本
  std::shared_ptr<Tensor> grad_src = grad_output;
  if (!grad_src->IsContiguous()) {
    grad_src = grad_src->CopiedContiguous();
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * K_total * D;
  int threads_per_block = 256;
  int num_blocks =
      static_cast<int>((total + threads_per_block - 1) / threads_per_block);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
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
            static_cast<const T *>(grad_src->DataPtr()), device_ptrs,
            device_offsets, N, D, num_inputs, K_total);

        CUDA_CHECK(cudaFreeAsync(device_ptrs, stream));
        CUDA_CHECK(cudaFreeAsync(device_offsets, stream));
      },
      "CUDA ConcatBackward");

  return grads;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONCAT_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONCAT_KERNEL(ConcatForward)
REGISTER_CUDA_CONCAT_KERNEL(ConcatBackward)

#undef REGISTER_CUDA_CONCAT_KERNEL
