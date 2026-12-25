// CUDA kernel for MaxPool2d: NCHW, FP32.
// Forward: max pooling with kernel (kH,kW), stride, padding.
// Backward: scatter gradient to argmax positions.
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

// ---------------------------------------------------------------------------
// Forward: each thread computes one output element
// ---------------------------------------------------------------------------
__global__ void MaxPool2dForwardKernel(const float *input, float *output, int N,
                                       int C, int H, int W, int H_out,
                                       int W_out, int kH, int kW, int stride,
                                       int padding) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * H_out * W_out;
  if (idx >= total) return;

  int w_out = idx % W_out;
  int h_out = (idx / W_out) % H_out;
  int c = (idx / (H_out * W_out)) % C;
  int n = idx / (C * H_out * W_out);

  float max_val = -1e30f;
  for (int kh = 0; kh < kH; ++kh) {
    for (int kw = 0; kw < kW; ++kw) {
      int h_in = h_out * stride + kh - padding;
      int w_in = w_out * stride + kw - padding;
      if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        float val = input[((n * C + c) * H + h_in) * W + w_in];
        if (val > max_val) max_val = val;
      }
    }
  }
  output[((n * C + c) * H_out + h_out) * W_out + w_out] = max_val;
}

std::shared_ptr<Tensor> MaxPool2dForward(const std::shared_ptr<Tensor> &input,
                                         int64_t kH, int64_t kW, int64_t stride,
                                         int64_t padding) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  int H_out = (H + 2 * padding - kH) / stride + 1;
  int W_out = (W + 2 * padding - kW) / stride + 1;
  auto device = input->GetDevice();

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, H_out, W_out}, DataType::kFLOAT32, device);

  int total = N * C * H_out * W_out;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  auto stream = GetStream(device);

  MaxPool2dForwardKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()), N, C, H, W, H_out, W_out, kH, kW,
      stride, padding);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

// ---------------------------------------------------------------------------
// Backward: each thread computes one input element's gradient
// grad_input = sum of grad_output where this input was the max
// ---------------------------------------------------------------------------
__global__ void MaxPool2dBackwardKernel(const float *input,
                                        const float *grad_output,
                                        float *grad_input, int N, int C, int H,
                                        int W, int H_out, int W_out, int kH,
                                        int kW, int stride, int padding) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * H * W;
  if (idx >= total) return;

  // Zero init
  grad_input[idx] = 0.0f;

  int w_in = idx % W;
  int h_in = (idx / W) % H;
  int c = (idx / (H * W)) % C;
  int n = idx / (C * H * W);

  float in_val = input[idx];
  float sum = 0.0f;

  // Find all output windows that include this input position
  for (int kh = 0; kh < kH; ++kh) {
    int h_base = h_in + padding - kh;
    if (h_base < 0 || h_base % stride != 0) continue;
    int h_out = h_base / stride;
    if (h_out < 0 || h_out >= H_out) continue;
    for (int kw = 0; kw < kW; ++kw) {
      int w_base = w_in + padding - kw;
      if (w_base < 0 || w_base % stride != 0) continue;
      int w_out = w_base / stride;
      if (w_out < 0 || w_out >= W_out) continue;

      // Check if this input is the max in the window
      float max_val = -1e30f;
      for (int mh = 0; mh < kH; ++mh) {
        for (int mw = 0; mw < kW; ++mw) {
          int mh_in = h_out * stride + mh - padding;
          int mw_in = w_out * stride + mw - padding;
          if (mh_in >= 0 && mh_in < H && mw_in >= 0 && mw_in < W) {
            float v = input[((n * C + c) * H + mh_in) * W + mw_in];
            if (v > max_val) max_val = v;
          }
        }
      }
      if (in_val >= max_val) {
        sum += grad_output[((n * C + c) * H_out + h_out) * W_out + w_out];
      }
    }
  }
  grad_input[idx] = sum;
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, int64_t kH, int64_t kW,
    int64_t stride, int64_t padding) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const auto &odims = grad_output->Dims();
  int H_out = odims[2], W_out = odims[3];
  auto device = input->GetDevice();

  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);

  int total = N * C * H * W;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  auto stream = GetStream(device);

  // Zero the grad_input first
  CUDA_CHECK(
      cudaMemsetAsync(grad_input->DataPtr(), 0, total * sizeof(float), stream));

  MaxPool2dBackwardKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), N, C, H, W, H_out, W_out, kH,
      kW, stride, padding);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MAXPOOL_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MAXPOOL_KERNEL(MaxPool2dForward)
REGISTER_CUDA_MAXPOOL_KERNEL(MaxPool2dBackward)

#undef REGISTER_CUDA_MAXPOOL_KERNEL
