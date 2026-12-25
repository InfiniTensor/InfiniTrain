#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
namespace {
template <typename Input>
__global__ void RotaryKernel(const Input *input, const float *freqs,
                             float *output, StrideLayout layout,
                             StrideLayout freq_layout, size_t pairs,
                             int64_t time, int64_t heads, int64_t half,
                             bool interleaved, bool inverse) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= pairs) return;
  const auto pair = index % half, row = index / half;
  const auto left = row * 2 * half + pair * (interleaved ? 2 : 1);
  const auto right = left + (interleaved ? 1 : half);
  const auto freq = ((row / heads % time) * half + pair) * 2;
  const float cosine = freqs[freq_layout.Offset(freq)];
  const float sine =
      freqs[freq_layout.Offset(freq + 1)] * (inverse ? -1.f : 1.f);
  const float first = static_cast<float>(input[layout.Offset(left)]);
  const float second = static_cast<float>(input[layout.Offset(right)]);
  output[left] = __fmul_rn(first, cosine) - __fmul_rn(second, sine);
  output[right] = __fmul_rn(first, sine) + __fmul_rn(second, cosine);
}
}  // namespace

std::shared_ptr<Tensor> Rotary(const std::shared_ptr<Tensor> &input,
                               const std::shared_ptr<Tensor> &freqs,
                               bool interleaved, bool inverse) {
  const auto &shape = input->Dims();
  CHECK_EQ(shape.size(), 4);
  CHECK_EQ(shape[3] % 2, 0);
  CHECK_EQ(freqs->NumElements(), shape[1] * shape[3]);
  CHECK(freqs->Dtype() == DataType::kFLOAT32 &&
        input->GetDevice() == freqs->GetDevice());
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  const auto pairs = input->NumElements() / 2;
  if (!pairs) return output;
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename Input>() {
        RotaryKernel<<<(pairs + 255) / 256, 256, 0, stream>>>(
            static_cast<const Input *>(input->DataPtr()),
            static_cast<const float *>(freqs->DataPtr()),
            static_cast<float *>(output->DataPtr()), LayoutOf(input),
            LayoutOf(freqs), pairs, shape[1], shape[2], shape[3] / 2,
            interleaved, inverse);
      },
      "CUDA Rotary");
  CUDA_CHECK(cudaGetLastError());
  return output;
}
}  // namespace infini_train::kernels::cuda

REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, Rotary)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Rotary,
                infini_train::kernels::cuda::Rotary)
