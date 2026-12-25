#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_bf16.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Tensors = std::vector<Ptr>;

struct HeadStrides {
  int64_t batch, head, time, feature;
};
struct RotaryShape {
  int64_t tokens, heads, groups, width;
};

// One thread per pair of features in the projection, with a unique writer
// for both components. Head replication is folded into the store (forward)
// or the reduction (backward). No temporary transposed tensor is needed.
template <bool backward, typename T>
__global__ void PackedRotaryKernel(RotaryShape shape, int64_t pairs,
                                   const float *freqs, T *packed, float *q,
                                   float *k, T *v, HeadStrides qs,
                                   HeadStrides ks, HeadStrides vs) {
  const auto [tokens, heads, groups, width] = shape;
  const auto repeat = heads / groups;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t col = (2 * i) % width;
    const int64_t row = (2 * i) / width;
    const int64_t head = row % (heads + 2 * groups);
    const int64_t bt = row / (heads + 2 * groups);
    const int64_t t = bt % tokens;
    const bool query = head < heads;
    const bool value = head >= heads + groups;
    const int64_t count = query ? 1 : repeat;
    const int64_t first = query ? head : ((head - heads) % groups) * repeat;
    const auto layout = query ? qs : (value ? vs : ks);
    const int64_t offset = bt / tokens * layout.batch + first * layout.head +
                           t * layout.time + col * layout.feature;
    const int64_t stride = layout.head;
    if (value) {
      if constexpr (backward) {
        float a = 0, b = 0;
        for (int64_t r = 0; v && r < count; ++r) {
          a += v[offset + r * stride];
          b += v[offset + r * stride + layout.feature];
        }
        packed[2 * i] = a;
        packed[2 * i + 1] = b;
      } else {
        for (int64_t r = 0; r < count; ++r) {
          v[offset + r * stride] = packed[2 * i];
          v[offset + r * stride + layout.feature] = packed[2 * i + 1];
        }
      }
      continue;
    }
    const float c = freqs[t * width + col];
    const float s = freqs[t * width + col + 1];
    auto *rotated = query ? q : k;
    if constexpr (backward) {
      float x = 0, y = 0;
      for (int64_t r = 0; rotated && r < count; ++r) {
        x += rotated[offset + r * stride];
        y += rotated[offset + r * stride + layout.feature];
      }
      packed[2 * i] = __fmul_rn(x, c) + __fmul_rn(y, s);
      packed[2 * i + 1] = __fmul_rn(y, c) - __fmul_rn(x, s);
    } else {
      const float x = static_cast<float>(packed[2 * i]);
      const float y = static_cast<float>(packed[2 * i + 1]);
      // Match separate FP32 products in the compositional RoPE path.
      const float a = __fmul_rn(x, c) - __fmul_rn(y, s);
      const float b = __fmul_rn(x, s) + __fmul_rn(y, c);
      for (int64_t r = 0; r < count; ++r) {
        rotated[offset + r * stride] = a;
        rotated[offset + r * stride + layout.feature] = b;
      }
    }
  }
}

template <bool backward, typename T>
void LaunchRotary(const Ptr &packed, const Ptr &freqs, const Tensors &out,
                  int64_t heads, int64_t groups) {
  auto device = packed->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const auto &dims = packed->Dims();
  const int64_t pairs = packed->NumElements() / 2;
  const RotaryShape shape{dims[1], heads, groups,
                          dims[2] / (heads + 2 * groups)};
  auto strides = [](const Ptr &tensor) {
    if (!tensor) return HeadStrides{};
    const auto &s = tensor->Strides();
    return HeadStrides{s[0], s[1], s[2], s[3]};
  };
  PackedRotaryKernel<backward, T>
      <<<std::min<int64_t>((pairs + 255) / 256, 65535), 256, 0, stream>>>(
          shape, pairs, static_cast<const float *>(freqs->DataPtr()),
          static_cast<T *>(packed->DataPtr()),
          out[0] ? static_cast<float *>(out[0]->DataPtr()) : nullptr,
          out[1] ? static_cast<float *>(out[1]->DataPtr()) : nullptr,
          out[2] ? static_cast<T *>(out[2]->DataPtr()) : nullptr,
          strides(out[0]), strides(out[1]), strides(out[2]));
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace

Tensors PackedRotaryForward(Ptr packed, Ptr freqs, int64_t heads,
                            int64_t groups) {
  const auto &d = packed->Dims();
  std::vector<int64_t> shape{d[0], heads, d[1], d[2] / (heads + 2 * groups)};
  auto allocate = [&](DataType dtype) {
    return std::make_shared<Tensor>(shape, dtype, packed->GetDevice());
  };
  Tensors outputs{allocate(DataType::kFLOAT32), allocate(DataType::kFLOAT32),
                  allocate(packed->Dtype())};
  if (packed->Dtype() == DataType::kBFLOAT16)
    LaunchRotary<false, nv_bfloat16>(packed, freqs, outputs, heads, groups);
  else
    LaunchRotary<false, float>(packed, freqs, outputs, heads, groups);
  return outputs;
}

Ptr PackedRotaryBackward(Tensors grads, Ptr freqs, std::vector<int64_t> dims,
                         int64_t heads, int64_t groups) {
  auto packed =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, freqs->GetDevice());
  LaunchRotary<true, float>(packed, freqs, grads, heads, groups);
  return packed;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, PackedRotaryForward,
                infini_train::kernels::cuda::PackedRotaryForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, PackedRotaryBackward,
                infini_train::kernels::cuda::PackedRotaryBackward)
