#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

struct RotaryLayout {
  int64_t tokens;
  int64_t heads;
  int64_t pairs;
  int64_t batch_stride;
  int64_t token_stride;
  int64_t head_stride;
  int64_t feature_stride;
};

template <typename T>
__global__ void RotaryEmbeddingKernel(const T *input, const float *freqs,
                                      float *output, RotaryLayout layout,
                                      size_t count, bool interleaved,
                                      bool backward) {
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index =
           static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += step) {
    const auto pair_index = static_cast<int64_t>(index);
    const auto row = pair_index / layout.pairs;
    const auto pair = pair_index % layout.pairs;
    const auto head = row % layout.heads;
    const auto batch_token = row / layout.heads;
    const auto token = batch_token % layout.tokens;
    const auto batch = batch_token / layout.tokens;
    const auto base = batch * layout.batch_stride +
                      token * layout.token_stride + head * layout.head_stride;
    const auto left = interleaved ? pair * 2 : pair;
    const auto right = interleaved ? left + 1 : left + layout.pairs;

    const float a =
        common::cuda::Cast<float>(input[base + left * layout.feature_stride]);
    const float b =
        common::cuda::Cast<float>(input[base + right * layout.feature_stride]);
    const auto freq_index = (token * layout.pairs + pair) * 2;
    const float cos = freqs[freq_index];
    const float sin = freqs[freq_index + 1];
    // Match the separate FP32 multiplies and add/subtract of the composite op.
    const float a_cos = __fmul_rn(a, cos);
    const float b_cos = __fmul_rn(b, cos);
    const float a_sin = __fmul_rn(a, sin);
    const float b_sin = __fmul_rn(b, sin);
    auto *out = output + row * (2 * layout.pairs);
    out[left] = backward ? __fadd_rn(a_cos, b_sin) : __fsub_rn(a_cos, b_sin);
    out[right] = backward ? __fsub_rn(b_cos, a_sin) : __fadd_rn(a_sin, b_cos);
  }
}

std::shared_ptr<Tensor> RotaryEmbedding(std::shared_ptr<Tensor> input,
                                        std::shared_ptr<Tensor> freqs,
                                        bool interleaved, bool backward) {
  const auto device = input->GetDevice();
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  const auto count = input->NumElements() / 2;
  if (count == 0) {
    return output;
  }
  const RotaryLayout layout{dims[1],    dims[2],    dims[3] / 2, strides[0],
                            strides[1], strides[2], strides[3]};
  auto *stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  const auto cuda_stream =
      static_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
  const auto *table = static_cast<const float *>(freqs->DataPtr());
  auto *out = static_cast<float *>(output->DataPtr());
  constexpr unsigned threads = 256;
  const auto blocks = std::min((count - 1) / threads + 1, size_t{65535});
  if (input->Dtype() == DataType::kBFLOAT16) {
    RotaryEmbeddingKernel<<<blocks, threads, 0, cuda_stream>>>(
        static_cast<const nv_bfloat16 *>(input->DataPtr()), table, out, layout,
        count, interleaved, backward);
  } else {
    RotaryEmbeddingKernel<<<blocks, threads, 0, cuda_stream>>>(
        static_cast<const float *>(input->DataPtr()), table, out, layout, count,
        interleaved, backward);
  }
  CUDA_CHECK(cudaGetLastError());
  return output;
}

}  // namespace

// Only Q/K use RotaryLayout. The frequency table is read as packed pairs.
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, RotaryEmbedding,
                            RotaryEmbedding, OperandLayout::kStrided,
                            OperandLayout::kContiguous)

}  // namespace infini_train::kernels::cuda
