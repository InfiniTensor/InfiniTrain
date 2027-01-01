#include <stdint.h>

#include <algorithm>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
struct RotaryLayout {
  int64_t batches, time, heads, pairs;
  int64_t batch_stride, time_stride, head_stride, channel_stride;
  int64_t freq_time_stride, freq_pair_stride, freq_component_stride;
};

// One thread rotates a pair. DataPtr already accounts for storage offsets.
// The transpose of the rotation uses the same code with the sine negated.
template <typename T>
__global__ void RotaryPairsKernel(const T *src, const float *freq, float *dst,
                                  RotaryLayout l, bool interleaved,
                                  bool backward) {
  for (int64_t b = blockIdx.z; b < l.batches; b += gridDim.z) {
    for (int64_t t = blockIdx.y; t < l.time; t += gridDim.y) {
      for (int64_t i =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < l.heads * l.pairs;
           i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t h = i / l.pairs;
        const int64_t p = i % l.pairs;
        const int64_t left = interleaved ? 2 * p : p;
        const int64_t right = left + (interleaved ? 1 : l.pairs);
        const auto *in =
            src + b * l.batch_stride + t * l.time_stride + h * l.head_stride;
        const auto *cs = freq + t * l.freq_time_stride + p * l.freq_pair_stride;
        auto *out = dst + ((b * l.time + t) * l.heads + h) * (2 * l.pairs);
        const float a = common::cuda::Cast<float>(in[left * l.channel_stride]);
        const float d = common::cuda::Cast<float>(in[right * l.channel_stride]);
        const float c = cs[0];
        const float s = backward ? -cs[l.freq_component_stride]
                                 : cs[l.freq_component_stride];
        // Match the separately rounded FP32 products of the unfused path.
        out[left] = __fmul_rn(a, c) - __fmul_rn(d, s);
        out[right] = __fmul_rn(a, s) + __fmul_rn(d, c);
      }
    }
  }
}
}  // namespace

std::shared_ptr<Tensor> RotaryPairs(std::shared_ptr<Tensor> input,
                                    std::shared_ptr<Tensor> freqs,
                                    bool interleaved, bool backward) {
  const auto &dims = input->Dims();
  const auto &s = input->Strides();
  const auto &f = freqs->Strides();
  const auto device = input->GetDevice();
  CHECK_EQ(dims.size(), 4);
  CHECK_EQ(freqs->Dims().size(), 3);
  CHECK(freqs->GetDevice() == device && freqs->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(freqs->Dims()[0], dims[1]);
  CHECK_EQ(freqs->Dims()[1] * 2, dims[3]);
  CHECK_EQ(freqs->Dims()[2], 2);
  const RotaryLayout layout{dims[0], dims[1], dims[2], dims[3] / 2, s[0], s[1],
                            s[2],    s[3],    f[0],    f[1],        f[2]};
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  if (input->NumElements() == 0) {
    return output;
  }
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 128;
  const dim3 grid(
      std::min<int64_t>((layout.heads * layout.pairs + kThreads - 1) / kThreads,
                        65535),
      std::min<int64_t>(layout.time, 65535),
      std::min<int64_t>(layout.batches, 65535));
  auto launch = [&]<typename T>() {
    RotaryPairsKernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const T *>(input->DataPtr()),
        static_cast<const float *>(freqs->DataPtr()),
        static_cast<float *>(output->DataPtr()), layout, interleaved, backward);
  };
  if (input->Dtype() == DataType::kBFLOAT16) {
    launch.template operator()<nv_bfloat16>();
  } else {
    CHECK(input->Dtype() == DataType::kFLOAT32);
    launch.template operator()<float>();
  }
  CUDA_CHECK(cudaGetLastError());
  auto &stats = feedback::StrideFeedback::Instance();
  if (stats.enabled()) {
    stats.Record(backward ? "RotaryBackward" : "RotaryForward",
                 feedback::StrideSupport::kNative,
                 interleaved ? "interleaved pairs" : "split halves",
                 feedback::DescribeLayout(*input));
  }
  return output;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryPairs,
                infini_train::kernels::cuda::RotaryPairs)
