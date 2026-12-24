#include <cstdint>
#include <memory>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 128;
using Reduction = cub::BlockReduce<float, kThreads>;

template <typename T>
__global__ void NormalizeHeads(const T *input, StridedLayout layout,
                               int64_t width, float eps, float *normalized,
                               float *inverse_rms) {
  const int64_t row = blockIdx.x;
  const auto element_stride = layout.strides[layout.rank - 1];
  const size_t base = layout.Offset(row * width);
  float sum = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    float x = common::cuda::Cast<float>(input[base + i * element_stride]);
    sum += x * x;
  }
  __shared__ typename Reduction::TempStorage scratch;
  __shared__ float scale;
  const float total = Reduction(scratch).Sum(sum);
  if (threadIdx.x == 0) {
    scale = rsqrtf(total / width + eps);
    inverse_rms[row] = scale;
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    normalized[row * width + i] =
        common::cuda::Cast<float>(input[base + i * element_stride]) * scale;
  }
}

__global__ void NormalizeHeadsGrad(const float *normalized,
                                   const float *inverse_rms, const float *grad,
                                   int64_t width, float *dx) {
  const int64_t row = blockIdx.x;
  const int64_t base = row * width;
  float dot = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    dot += grad[base + i] * normalized[base + i];
  __shared__ typename Reduction::TempStorage scratch;
  __shared__ float mean;
  const float total = Reduction(scratch).Sum(dot);
  if (threadIdx.x == 0) mean = total / width;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    dx[base + i] =
        (grad[base + i] - normalized[base + i] * mean) * inverse_rms[row];
}

cudaStream_t StreamFor(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> RMSNormalizeHeadsForward(
    const std::shared_ptr<Tensor> &input, float eps) {
  const auto &sizes = input->Dims();
  CHECK(!sizes.empty() && sizes.size() <= StridedLayout::kMaxRank);
  const auto layout = StridedLayout::From(*input);
  const auto device = input->GetDevice();
  auto y = std::make_shared<Tensor>(sizes, DataType::kFLOAT32, device);
  auto inv = std::make_shared<Tensor>(
      std::vector<int64_t>(sizes.begin(), sizes.end() - 1), DataType::kFLOAT32,
      device);
  const auto stream = StreamFor(device);
  auto launch = [&]<typename T>() {
    NormalizeHeads<<<inv->NumElements(), kThreads, 0, stream>>>(
        static_cast<const T *>(input->DataPtr()), layout, sizes.back(), eps,
        static_cast<float *>(y->DataPtr()),
        static_cast<float *>(inv->DataPtr()));
  };
  if (input->Dtype() == DataType::kFLOAT32) {
    launch.template operator()<float>();
  } else {
    CHECK(input->Dtype() == DataType::kBFLOAT16);
    launch.template operator()<__nv_bfloat16>();
  }
  CUDA_CHECK(cudaGetLastError());
  return {y, inv};
}

std::shared_ptr<Tensor> RMSNormalizeHeadsBackward(
    const std::shared_ptr<Tensor> &normalized,
    const std::shared_ptr<Tensor> &inverse_rms,
    const std::shared_ptr<Tensor> &grad) {
  const auto device = normalized->GetDevice();
  const auto dy = grad->Dtype() == DataType::kFLOAT32
                      ? grad
                      : std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  auto dx =
      std::make_shared<Tensor>(normalized->Dims(), DataType::kFLOAT32, device);
  NormalizeHeadsGrad<<<inverse_rms->NumElements(), kThreads, 0,
                       StreamFor(device)>>>(
      static_cast<const float *>(normalized->DataPtr()),
      static_cast<const float *>(inverse_rms->DataPtr()),
      static_cast<const float *>(dy->DataPtr()), normalized->Dims().back(),
      static_cast<float *>(dx->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return dx;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                RMSNormalizeHeadsForward,
                infini_train::kernels::cuda::RMSNormalizeHeadsForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                RMSNormalizeHeadsBackward,
                infini_train::kernels::cuda::RMSNormalizeHeadsBackward)
