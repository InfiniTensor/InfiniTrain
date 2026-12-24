#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
struct RotaryLayout {
  int64_t time;
  int64_t heads;
  int64_t width;
  int64_t strides[4];
};

// Each thread owns both outputs. Read from the actual QKV pitch in forward
// and from the transposed attention gradient in backward, including offsets.
template <typename T>
__global__ void RotatePairsKernel(const T *x, const float *table, float *out,
                                  RotaryLayout meta, size_t count,
                                  bool interleaved, bool inverse) {
  const size_t half_width = meta.width / 2;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += blockDim.x * gridDim.x) {
    const size_t row = index / half_width;
    const size_t i = index % half_width;
    const size_t t = row / meta.heads % meta.time;
    const size_t origin = row / meta.heads / meta.time * meta.strides[0] +
                          t * meta.strides[1] +
                          row % meta.heads * meta.strides[2];
    const size_t left = interleaved ? 2 * i : i;
    const size_t right = left + (interleaved ? 1 : half_width);
    const float a = static_cast<float>(x[origin + left * meta.strides[3]]);
    const float b = static_cast<float>(x[origin + right * meta.strides[3]]);
    const float c = table[t * meta.width + 2 * i];
    const float s =
        table[t * meta.width + 2 * i + 1] * (inverse ? -1.0f : 1.0f);
    // Preserve the separate product roundings of the reference expression.
    out[row * meta.width + left] = __fmul_rn(a, c) - __fmul_rn(b, s);
    out[row * meta.width + right] = __fmul_rn(a, s) + __fmul_rn(b, c);
  }
}
}  // namespace

void RotatePairs(Tensor *input, Tensor *freqs, Tensor *output, bool interleaved,
                 bool inverse) {
  const auto device = input->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const auto &dims = input->Dims();
  const auto &pitch = input->Strides();
  RotaryLayout meta{
      dims[1], dims[2], dims[3], {pitch[0], pitch[1], pitch[2], pitch[3]}};
  const size_t count = input->NumElements() / 2;
  const int blocks = std::min<size_t>((count + 255) / 256, 65535);
  auto launch = [&]<typename T>() {
    RotatePairsKernel<<<blocks, 256, 0, stream>>>(
        static_cast<const T *>(input->DataPtr()),
        static_cast<const float *>(freqs->DataPtr()),
        static_cast<float *>(output->DataPtr()), meta, count, interleaved,
        inverse);
  };
  if (input->Dtype() == DataType::kBFLOAT16) {
    launch.template operator()<nv_bfloat16>();
  } else {
    launch.template operator()<float>();
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, RotatePairs,
                infini_train::kernels::cuda::RotatePairs)
