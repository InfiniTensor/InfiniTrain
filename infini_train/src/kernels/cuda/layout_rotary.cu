#include <algorithm>
#include <cstdint>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/transformer/rotary_layout.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::nn {
namespace {
struct Strides {
  int64_t v[4]{};
};
Strides MakeStrides(const int64_t* src, int rank) {
  Strides result;
  if (src) std::copy_n(src, rank, result.v);
  return result;
}
cudaStream_t Stream(Device d) {
  return static_cast<core::cuda::CudaStream*>(
             core::GetDeviceGuardImpl(d.type())->GetStream(d))
      ->cuda_stream();
}
struct Position {
  int64_t batch, time, head, pair, left, right;
};
__device__ Position PositionAt(int64_t i, RotaryHeadLayout s) {
  const int64_t half = s.width / 2, heads = s.heads + 2 * s.kv_heads;
  auto pair = i % half;
  i /= half;
  auto head = i % heads;
  i /= heads;
  auto left = s.interleaved ? 2 * pair : pair;
  return {i / s.tokens, i % s.tokens, head,
          pair,         left,         left + (s.interleaved ? 1 : half)};
}
__device__ void Rotate(float a, float b, float c, float s, float& x, float& y) {
  // The reference rounds each multiplication before adding the products.
  // Using non-fused multiplies preserves that arithmetic in the fused kernel.
  float ac = __fmul_rn(a, c), bs = __fmul_rn(b, s);
  float as = __fmul_rn(a, s), bc = __fmul_rn(b, c);
  x = ac - bs;
  y = as + bc;
}
template <class Scalar, class Output>
__global__ void RotateProjection(RotaryHeadLayout s, Strides xs, Strides fs,
                                 const Scalar* packed, const float* freq,
                                 Output* q, Output* k, Scalar* v,
                                 int64_t count) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    auto p = PositionAt(i, s);
    auto x = packed + p.batch * xs.v[0] + p.time * xs.v[1] +
             p.head * s.width * xs.v[2];
    if (p.head >= s.heads + s.kv_heads) {
      auto dst = v + ((p.batch * s.kv_heads + p.head - s.heads - s.kv_heads) *
                          s.tokens +
                      p.time) *
                         s.width;
      dst[p.left] = x[p.left * xs.v[2]];
      dst[p.right] = x[p.right * xs.v[2]];
      continue;
    }
    auto f = freq + p.time * fs.v[0] + p.pair * fs.v[1];
    float a, b;
    Rotate(common::cuda::Cast<float>(x[p.left * xs.v[2]]),
           common::cuda::Cast<float>(x[p.right * xs.v[2]]), f[0], f[fs.v[2]], a,
           b);
    if (p.head < s.heads) {
      auto dst =
          q + ((p.batch * s.heads + p.head) * s.tokens + p.time) * s.width;
      dst[p.left] = common::cuda::Cast<Output>(a);
      dst[p.right] = common::cuda::Cast<Output>(b);
    } else {
      auto dst =
          k + (p.batch * s.kv_heads + p.head - s.heads) * s.width * s.tokens +
          p.time;
      dst[p.left * s.tokens] = common::cuda::Cast<Output>(a);
      dst[p.right * s.tokens] = common::cuda::Cast<Output>(b);
    }
  }
}
__global__ void RotaryProjectionGrad(RotaryHeadLayout s, Strides fs, Strides qs,
                                     Strides ks, Strides vs, const float* freq,
                                     const float* q, const float* k,
                                     const float* v, float* packed,
                                     int64_t count) {
  const int64_t repeats = s.heads / s.kv_heads;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    auto p = PositionAt(i, s);
    auto dst =
        packed +
        ((p.batch * s.tokens + p.time) * (s.heads + 2 * s.kv_heads) + p.head) *
            s.width;
    if (p.head >= s.heads + s.kv_heads) {
      const int64_t base = p.batch * vs.v[0] +
                           (p.head - s.heads - s.kv_heads) * vs.v[1] +
                           p.time * vs.v[2];
      dst[p.left] = v ? v[base + p.left * vs.v[3]] : 0.f;
      dst[p.right] = v ? v[base + p.right * vs.v[3]] : 0.f;
      continue;
    }
    float a = 0.f, b = 0.f;
    if (p.head < s.heads && q) {
      auto src = q + p.batch * qs.v[0] + p.head / repeats * qs.v[1] +
                 ((p.head % repeats) * s.tokens + p.time) * qs.v[2];
      a = src[p.left * qs.v[3]];
      b = src[p.right * qs.v[3]];
    } else if (p.head >= s.heads && k) {
      auto src = k + p.batch * ks.v[0] + (p.head - s.heads) * ks.v[1] +
                 p.time * ks.v[3];
      a = src[p.left * ks.v[2]];
      b = src[p.right * ks.v[2]];
    }
    auto f = freq + p.time * fs.v[0] + p.pair * fs.v[1];
    Rotate(a, b, f[0], -f[fs.v[2]], dst[p.left], dst[p.right]);
  }
}
void RotaryHeadForward(Device device, RotaryHeadLayout s, DataType dtype,
                       DataType qk_type, const int64_t* xs, const int64_t* fs,
                       const void* x, const void* f, void* q, void* k,
                       void* v) {
  auto count = s.batch * s.tokens * (s.heads + 2 * s.kv_heads) * (s.width / 2);
  auto blocks =
      static_cast<int>(std::min<int64_t>((count - 1) / 256 + 1, 65535));
  auto st = Stream(device);
  using Types = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>;
  core::cuda::DispatchCudaFunc<Types, Types>(
      {dtype, qk_type},
      [&]<class T, class Output>() {
        RotateProjection<<<blocks, 256, 0, st>>>(
            s, MakeStrides(xs, 3), MakeStrides(fs, 3), static_cast<const T*>(x),
            static_cast<const float*>(f), static_cast<Output*>(q),
            static_cast<Output*>(k), static_cast<T*>(v), count);
      },
      "strided rotary projection");
  CUDA_CHECK(cudaGetLastError());
}
void RotaryHeadBackward(Device device, RotaryHeadLayout s, const int64_t* fs,
                        const int64_t* qs, const int64_t* ks, const int64_t* vs,
                        const void* f, const void* q, const void* k,
                        const void* v, void* x) {
  auto count = s.batch * s.tokens * (s.heads + 2 * s.kv_heads) * (s.width / 2);
  auto blocks =
      static_cast<int>(std::min<int64_t>((count - 1) / 256 + 1, 65535));
  RotaryProjectionGrad<<<blocks, 256, 0, Stream(device)>>>(
      s, MakeStrides(fs, 3), MakeStrides(qs, 4), MakeStrides(ks, 4),
      MakeStrides(vs, 4), static_cast<const float*>(f),
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<float*>(x), count);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCUDA, RotaryHeadForward, RotaryHeadForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, RotaryHeadBackward,
                RotaryHeadBackward)
}  // namespace infini_train::nn
