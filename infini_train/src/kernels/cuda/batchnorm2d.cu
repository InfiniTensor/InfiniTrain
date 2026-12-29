#include "infini_train/src/kernels/batchnorm2d.h"

#include <cstdlib>
#include <limits>
#include <string_view>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/deterministic.h"
namespace infini_train::kernels::cuda {
#ifdef USE_VISION_CUDNN
namespace vision_dnn {
void Normalize(bn::ForwardArgs, float *, cudaStream_t, Device);
void NormalizeBackward(bn::BackwardArgs, cudaStream_t);
}  // namespace vision_dnn
#endif
namespace {
#ifdef USE_VISION_CUDNN
__global__ void IncrementBatches(int64_t *count) { ++*count; }
// Save the normalized input independently of the affine weight (which may be
// zero).
__global__ void SaveNormalized(bn::ForwardArgs a, const float *mean) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.shape.channels * a.shape.samples) return;
  auto c = i / a.shape.spatial % a.shape.channels;
  a.normalized[i] = (a.input[i] - mean[c]) * a.invstd[c];
  if (i == 0) ++*a.batches;
}
#endif
struct Block {
  int id;
  static constexpr int size = 128;
  double *scratch;
  __device__ double Sum(double value) const {
    scratch[id] = value;
    __syncthreads();
    for (int half = size / 2; half; half /= 2) {
      if (id < half) scratch[id] += scratch[id + half];
      __syncthreads();
    }
    double result = scratch[0];
    __syncthreads();
    return result;
  }
};
template <class Args>
__global__ void Kernel(Args a) {
  __shared__ double scratch[Block::size];
  Block group{int(threadIdx.x), scratch};
  if constexpr (std::is_same_v<Args, bn::ForwardArgs>)
    bn::Forward(a, blockIdx.x, group);
  else
    bn::Backward(a, blockIdx.x, group);
}
template <class Args>
void Launch(Args a, Device device) {
  core::DeviceGuard guard(device);
  auto *stream = static_cast<core::cuda::CudaStream *>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
#ifdef USE_VISION_CUDNN
  if constexpr (std::is_same_v<Args, bn::ForwardArgs>) {
    const char *flag = std::getenv("INFINITRAIN_CUDNN_BN");
    auto count = a.shape.samples * a.shape.channels;
    if ((DeterministicVision() || (flag && std::string_view(flag) == "1")) &&
        a.shape.training && a.shape.channels % 4 == 0 && a.eps >= 1e-5f &&
        a.momentum >= 0 && a.momentum <= 1 &&
        count <= std::numeric_limits<int>::max() &&
        a.shape.samples / a.shape.spatial <= 65535) {
      auto st = stream->cuda_stream();
      if (DeterministicVision() && a.reserve) {
        vision_dnn::Normalize(a, nullptr, st, device);
        IncrementBatches<<<1, 1, 0, st>>>(a.batches);
        CHECK_EQ(cudaGetLastError(), cudaSuccess);
        return;
      }
      float *mean = nullptr;
      CHECK_EQ(cudaMallocAsync(&mean, a.shape.channels * sizeof(float), st),
               cudaSuccess);
      vision_dnn::Normalize(a, mean, st, device);
      SaveNormalized<<<(count + 255) / 256, 256, 0, st>>>(a, mean);
      CHECK_EQ(cudaGetLastError(), cudaSuccess);
      CHECK_EQ(cudaFreeAsync(mean, st), cudaSuccess);
      return;
    }
  } else if (a.reserve) {
    vision_dnn::NormalizeBackward(a, stream->cuda_stream());
    return;
  }
#endif
  Kernel<<<a.shape.channels, Block::size, 0, stream->cuda_stream()>>>(a);
  auto status = cudaGetLastError();
  CHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, BatchNorm2dForward,
                Launch<bn::ForwardArgs>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, BatchNorm2dBackward,
                Launch<bn::BackwardArgs>)
}  // namespace
}  // namespace infini_train::kernels::cuda
