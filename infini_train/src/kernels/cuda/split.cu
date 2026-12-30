#include <algorithm>
#include <numeric>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
template <typename T>
__global__ void SplitForwardKernel(const T *input, T *output, int64_t N,
                                   int64_t H_in, int64_t H_out, int64_t W,
                                   int64_t start_idx) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H_out * W) {
    return;
  }

  const int64_t row = idx / (H_out * W);
  const int64_t col = idx % (H_out * W);
  output[idx] = input[(row * H_in + start_idx) * W + col];
}

std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto &input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());

  std::vector<std::shared_ptr<Tensor>> outputs;
  auto dtype = input->Dtype();

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t W =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t H_in = input_dims[dim];

  for (int64_t start = 0; start < H_in; start += split_size) {
    auto output_dims = input_dims;
    const int64_t H_out = std::min(split_size, H_in - start);
    output_dims[dim] = H_out;

    auto output =
        std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

    if (output->NumElements() == 0) {
      outputs.push_back(std::move(output));
      continue;
    }

    const int64_t total = N * H_out * W;
    int threads_per_block = 256;
    int num_blocks = (total + threads_per_block - 1) / threads_per_block;

    auto device = input->GetDevice();
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          SplitForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), N, H_in, H_out, W, start);
        },
        "CUDA SplitForward");

    outputs.push_back(std::move(output));
  }

  return outputs;
}

template <typename T>
__global__ void SplitBackwardKernel(const T *const *grad_outputs, T *grad_input,
                                    int64_t N, int64_t H_in, int64_t W,
                                    int64_t split_size, int64_t num_splits,
                                    const int64_t *H_outs) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = N * H_in * W;
  if (idx >= total) {
    return;
  }

  int64_t w = idx % W;
  int64_t h = (idx / W) % H_in;
  int64_t n = idx / (H_in * W);

  int64_t split_idx = h / split_size;
  if (split_idx >= num_splits) {
    return;
  }

  int64_t H_out = H_outs[split_idx];
  int64_t local_h = h - split_idx * split_size;

  if (local_h >= H_out) {
    return;
  }

  const T *grad_output = grad_outputs[split_idx];
  T value = grad_output[(n * H_out + local_h) * W + w];
  grad_input[(n * H_in + h) * W + w] = value;
}

// Keep common attention splits entirely in kernel parameters. Each source
// has its own strides: a transposed head gradient needs no staging copy.
template <typename T>
struct SplitSource {
  const T *data;
  StridedIndex layout;

  __device__ __forceinline__ T Read(int64_t linear) const {
    return data[layout.Offset(linear)];
  }
};

template <typename T>
__global__ void JoinSplitRowsKernel(SplitSource<T> first, SplitSource<T> second,
                                    SplitSource<T> third, T *output,
                                    int64_t rows, int64_t width, int64_t part,
                                    int64_t middle) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= width) {
    return;
  }
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    T value;
    if (col < part) {
      value = first.Read(row * part + col);
    } else if (col < part + middle) {
      value = second.Read(row * middle + col - part);
    } else {
      value = third.Read(row * (width - part - middle) + col - part - middle);
    }
    output[row * width + col] = value;
  }
}

template <typename T>
std::shared_ptr<Tensor> LaunchSplitBackward(
    const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  CHECK_LT(dim, input_dims.size());

  const auto &grad = grad_outputs[0];
  auto dtype = grad->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad->GetDevice());
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }

  int64_t N = std::accumulate(input_dims.begin(), input_dims.begin() + dim,
                              int64_t{1}, std::multiplies<int64_t>());
  int64_t W = std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                              int64_t{1}, std::multiplies<int64_t>());
  int64_t H_in = input_dims[dim];
  int64_t num_splits = grad_outputs.size();

  auto device = grad->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  if (num_splits == 2 || num_splits == 3) {
    // A packed GQA gradient has widths Q, K, K. The middle source may
    // therefore be narrower than the first even when a third is present.
    const int64_t middle = grad_outputs[1]->Dims().at(dim);
    CHECK_EQ(grad->Dims().at(dim), split_size);
    CHECK_EQ(H_in - split_size - middle,
             num_splits == 3 ? grad_outputs[2]->Dims().at(dim) : 0);
    constexpr int kThreads = 256;
    const auto width = H_in * W;
    const dim3 grid((width + kThreads - 1) / kThreads,
                    std::min<int64_t>(N, 65535));
    auto sources = grad_outputs;
    auto make_source = [&](int i) {
      const auto layout = PrepareStridedIndex(sources[i], "SplitBackward");
      return SplitSource<T>{static_cast<const T *>(sources[i]->DataPtr()),
                            layout};
    };
    const auto first = make_source(0);
    const auto second = make_source(1);
    const auto third = num_splits == 3 ? make_source(2) : SplitSource<T>{};
    JoinSplitRowsKernel<<<grid, kThreads, 0, stream>>>(
        first, second, third, static_cast<T *>(grad_input->DataPtr()), N, width,
        split_size * W, middle * W);
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }
  // The general pointer-table kernel expects dense inputs.
  grad_input->Fill(0.0);
  auto sources = grad_outputs;
  std::vector<const T *> host_grad_output_ptrs;
  for (auto &source : sources) {
    if (!source->IsContiguous()) {
      utils::StrideFeedback::Instance().Record(
          "SplitBackward", "kernel", device.type(),
          utils::StrideSupportStatus::kMaterializedFallback,
          "general_split_requires_dense", source->Dims(), source->Strides(),
          source->StorageOffset());
      source = source->Detach()->Contiguous();
    }
    host_grad_output_ptrs.push_back(static_cast<const T *>(source->DataPtr()));
  }

  void *device_ptr;
  const T **device_grad_output_ptrs;
  int64_t *device_H_outs;
  cudaMallocAsync(&device_ptr, (sizeof(T *) + sizeof(int64_t)) * num_splits,
                  stream);
  device_grad_output_ptrs = (const T **)(device_ptr);
  device_H_outs =
      reinterpret_cast<int64_t *>(device_grad_output_ptrs + num_splits);

  cudaMemcpyAsync(device_grad_output_ptrs, host_grad_output_ptrs.data(),
                  sizeof(T *) * num_splits, cudaMemcpyHostToDevice, stream);

  // init H_out for each split
  std::vector<int64_t> H_outs(num_splits);
  for (int64_t i = 0; i < num_splits; ++i) {
    H_outs[i] = std::min(split_size, H_in - i * split_size);
  }

  cudaMemcpyAsync(device_H_outs, H_outs.data(), sizeof(int64_t) * num_splits,
                  cudaMemcpyHostToDevice, stream);

  int64_t total_elements = N * H_in * W;
  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  SplitBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
      device_grad_output_ptrs, static_cast<T *>(grad_input->DataPtr()), N, H_in,
      W, split_size, num_splits, device_H_outs);

  cudaFreeAsync(device_ptr, stream);

  return grad_input;
}

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  CHECK_LT(dim, input_dims.size());

  return core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_outputs[0]->Dtype(),
      [=]<typename T>() {
        return LaunchSplitBackward<T>(input_dims, split_size, dim,
                                      grad_outputs);
      },
      "CUDA SplitBackward");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SPLIT_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SPLIT_KERNEL(SplitForward)
REGISTER_CUDA_SPLIT_KERNEL(SplitBackward)

#undef REGISTER_CUDA_SPLIT_KERNEL
