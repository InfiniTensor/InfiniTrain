#include "infini_train/src/kernels/vision.h"

#include <cstdint>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using vision::PoolShape;
constexpr int kThreads = 256;

__global__ void MaxPoolForwardKernel(PoolShape shape, int64_t count,
                                     const float *x, float *y,
                                     int64_t *indices) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) vision::MaxPoolForward(shape, i, x, y, indices);
}

__global__ void MaxPoolBackwardKernel(PoolShape shape, int64_t count,
                                      const float *dy, const int64_t *indices,
                                      float *dx) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dx[i] = vision::MaxPoolBackward(shape, i, dy, indices);
}

__global__ void ReLU6ForwardKernel(int64_t count, const float *x, float *y) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) y[i] = vision::ReLU6Forward(x[i]);
}

__global__ void ReLU6BackwardKernel(int64_t count, const float *y,
                                    const float *dy, float *dx) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dx[i] = vision::ReLU6Backward(y[i], dy[i]);
}

cudaStream_t GetStream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

void CheckLaunch() {
  const auto status = cudaGetLastError();
  CHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

void MaxPoolForward(PoolShape shape, int64_t count, const float *x, float *y,
                    int64_t *indices, Device device) {
  if (count == 0) return;
  core::DeviceGuard guard(device);
  MaxPoolForwardKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                         GetStream(device)>>>(shape, count, x, y, indices);
  CheckLaunch();
}

void MaxPoolBackward(PoolShape shape, int64_t count, const float *dy,
                     const int64_t *indices, float *dx, Device device) {
  if (count == 0) return;
  core::DeviceGuard guard(device);
  MaxPoolBackwardKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                          GetStream(device)>>>(shape, count, dy, indices, dx);
  CheckLaunch();
}

void ReLU6Forward(int64_t count, const float *x, float *y, Device device) {
  if (count == 0) return;
  core::DeviceGuard guard(device);
  ReLU6ForwardKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                       GetStream(device)>>>(count, x, y);
  CheckLaunch();
}

void ReLU6Backward(int64_t count, const float *y, const float *dy, float *dx,
                   Device device) {
  if (count == 0) return;
  core::DeviceGuard guard(device);
  ReLU6BackwardKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                        GetStream(device)>>>(count, y, dy, dx);
  CheckLaunch();
}
}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCUDA, MaxPool2dForward, MaxPoolForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, MaxPool2dBackward, MaxPoolBackward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, ReLU6Forward, ReLU6Forward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, ReLU6Backward, ReLU6Backward)
}  // namespace infini_train::kernels::cuda
