// CUDA kernel for AdaptiveAvgPool2d: NCHW, FP32.
// Forward: adaptive average pooling to output_size x output_size.
// Backward: scatter gradient uniformly to input elements.
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

static cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

// PyTorch adaptive avg pool window computation
// start = floor(i * H / out), end = ceil((i+1) * H / out)
__device__ __forceinline__ int adap_start(int i, int in_size, int out_size) {
  return (int)(i * in_size / out_size);
}
__device__ __forceinline__ int adap_end(int i, int in_size, int out_size) {
  return (int)((i + 1) * in_size + out_size - 1) / out_size;  // ceil div
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
__global__ void AdaptiveAvgPool2dForwardKernel(const float *input,
                                               float *output, int N, int C,
                                               int H, int W, int out_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * out_size * out_size;
  if (idx >= total) return;

  int oh = idx % out_size;
  int ow = (idx / out_size) % out_size;
  int c = (idx / (out_size * out_size)) % C;
  int n = idx / (C * out_size * out_size);

  int h_start = adap_start(oh, H, out_size);
  int h_end = adap_end(oh, H, out_size);
  int w_start = adap_start(ow, W, out_size);
  int w_end = adap_end(ow, W, out_size);
  int kh = h_end - h_start;
  int kw = w_end - w_start;
  int count = kh * kw;

  float sum = 0.0f;
  for (int h = h_start; h < h_end; ++h) {
    for (int w = w_start; w < w_end; ++w) {
      sum += input[((n * C + c) * H + h) * W + w];
    }
  }
  output[((n * C + c) * out_size + oh) * out_size + ow] = sum / count;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_size) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  int os = output_size;
  auto device = input->GetDevice();

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, os, os},
                                         DataType::kFLOAT32, device);

  int total = N * C * os * os;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  auto stream = GetStream(device);

  AdaptiveAvgPool2dForwardKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()), N, C, H, W, os);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

// ---------------------------------------------------------------------------
// Backward: each input element accumulates from output windows that include it
// grad_input[h,w] += grad_output[oh,ow] / (kh * kw) for each window containing
// (h,w)
// ---------------------------------------------------------------------------
__global__ void AdaptiveAvgPool2dBackwardKernel(const float *grad_output,
                                                float *grad_input, int N, int C,
                                                int H, int W, int out_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * H * W;
  if (idx >= total) return;

  int w_in = idx % W;
  int h_in = (idx / W) % H;
  int c = (idx / (H * W)) % C;
  int n = idx / (C * H * W);

  float sum = 0.0f;
  for (int oh = 0; oh < out_size; ++oh) {
    int h_start = adap_start(oh, H, out_size);
    int h_end = adap_end(oh, H, out_size);
    if (h_in < h_start || h_in >= h_end) continue;
    for (int ow = 0; ow < out_size; ++ow) {
      int w_start = adap_start(ow, W, out_size);
      int w_end = adap_end(ow, W, out_size);
      if (w_in < w_start || w_in >= w_end) continue;
      int kh = h_end - h_start;
      int kw = w_end - w_start;
      float go = grad_output[((n * C + c) * out_size + oh) * out_size + ow];
      sum += go / (kh * kw);
    }
  }
  grad_input[idx] = sum;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t output_size) {
  int N = input_dims[0], C = input_dims[1], H = input_dims[2],
      W = input_dims[3];
  int os = output_size;
  auto device = grad_output->GetDevice();

  auto grad_input =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);

  int total = N * C * H * W;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  auto stream = GetStream(device);

  AdaptiveAvgPool2dBackwardKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), N, C, H, W, os);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ADAPAVGPOOL_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ADAPAVGPOOL_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_ADAPAVGPOOL_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_ADAPAVGPOOL_KERNEL
