#include <algorithm>
#include <numeric>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/views.h"

namespace infini_train::kernels::cuda {
using views::SplitForward;
template <typename T>
__global__ void SplitBackwardKernel(const T *const *grad_outputs, T *grad_input,
                                    int64_t N, int64_t H_in, int64_t W,
                                    int64_t split_size, int64_t num_splits,
                                    const int64_t *H_outs) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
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

// Merge three split gradients directly into [B,T,3,H,D], including a
// transposed key. One pass, independent of the input row pitches.
template <class T>
struct HeadGradient {
  const T *data;
  int64_t b, t, h, d;
};

template <class T>
__global__ void MergeHeads(HeadGradient<T> q, HeadGradient<T> k,
                           HeadGradient<T> v, T *out, int n, int tokens,
                           int heads, int width) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = i / width;
  int h = row % heads;
  row /= heads;
  int group = row % 3;
  row /= 3;
  auto x = group == 0 ? q : (group == 1 ? k : v);
  out[i] = x.data[(row / tokens) * x.b + (row % tokens) * x.t + h * x.h +
                  (i % width) * x.d];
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
  if (!grad_input->NumElements()) return grad_input;
  int64_t N = std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                              std::multiplies<int64_t>());
  int64_t W = std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                              std::multiplies<int64_t>());
  int64_t H_in = input_dims[dim];
  int64_t num_splits = grad_outputs.size();

  auto device = grad->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  if (input_dims.size() == 5 && dim == 2 && split_size == 1 && H_in == 3 &&
      num_splits == 3 && grad_input->NumElements() <= INT32_MAX) {
    auto arg = [&](int i) {
      const auto &x = grad_outputs[i];
      CHECK(x->Dtype() == dtype);
      const auto &s = x->Strides();
      return HeadGradient<T>{static_cast<const T *>(x->DataPtr()), s[0], s[1],
                             s[3], s[4]};
    };
    auto n = grad_input->NumElements();
    MergeHeads<<<(n + 255) / 256, 256, 0, stream>>>(
        arg(0), arg(1), arg(2), static_cast<T *>(grad_input->DataPtr()), n,
        input_dims[1], input_dims[3], input_dims[4]);
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }
  grad_input->Fill(0.0);
  std::vector<std::shared_ptr<Tensor>> packed;
  // init the array of grad_output ptrs
  std::vector<const T *> host_grad_output_ptrs;
  for (const auto &grad_output : grad_outputs) {
    if (!grad_output->IsContiguous())
      StrideFeedback::Record("SplitBackward", packed.size(), *grad_output,
                             StridePath::kMaterialized, "dense merge");
    packed.push_back(grad_output->Contiguous());
    host_grad_output_ptrs.push_back(
        static_cast<const T *>(packed.back()->DataPtr()));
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
  for (int i = 0; i < num_splits; ++i) {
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
