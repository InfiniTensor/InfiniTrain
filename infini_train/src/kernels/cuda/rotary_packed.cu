#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

// Each lane owns a real/imaginary pair. Preserve the unfused rounding at
// the product boundary even when the compiler enables contraction.
__device__ float2 Rotate(float x, float y, float c, float s) {
  return make_float2(__fmul_rn(x, c) - __fmul_rn(y, s),
                     __fmul_rn(x, s) + __fmul_rn(y, c));
}

template <class T>
__global__ void RotatePackedHeads(const T *packed, const float *freq, float *q,
                                  float *k, T *v, int count, int heads,
                                  int groups, int time, int width) {
  int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  int d = i % width;
  int row = i / width;
  int t = row % time;
  int h = (row / time) % heads;
  int batch = row / time / heads;
  int base = (batch * time + t) * (heads + 2 * groups) * width + d;
  int qi = base + h * width;
  int ki = base + (heads + h / (heads / groups)) * width;
  int vi = ki + groups * width;
  float c = freq[t * width + d], s = freq[t * width + d + 1];
  float2 qr = Rotate(float(packed[qi]), float(packed[qi + 1]), c, s);
  float2 kr = Rotate(float(packed[ki]), float(packed[ki + 1]), c, s);
  q[i] = qr.x;
  q[i + 1] = qr.y;
  k[i] = kr.x;
  k[i + 1] = kr.y;
  v[i] = packed[vi];
  v[i + 1] = packed[vi + 1];
}

struct HeadGrad {
  const float *p;
  int64_t sb, sh, st, sd;
  __device__ float2 Read(int b, int h, int t, int d) const {
    auto index = b * sb + h * sh + t * st + d * sd;
    return make_float2(p[index], p[index + sd]);
  }
};

// One writer per packed pair. Reduce repeated KV heads in increasing order,
// then apply the transpose rotation. No atomics or padded slice gradients.
__global__ void PackedHeadGrad(HeadGrad q, HeadGrad k, HeadGrad v,
                               const float *freq, float *dx, int count,
                               int heads, int groups, int time, int width) {
  int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  int d = i % width;
  int row = i / width;
  int h = row % (heads + 2 * groups);
  int token = row / (heads + 2 * groups);
  int b = token / time, t = token % time;
  float2 g;
  if (h < heads) {
    g = q.Read(b, h, t, d);
  } else {
    int repeat = heads / groups;
    int first = (h - heads) % groups * repeat;
    auto grad = h < heads + groups ? k : v;
    g = make_float2(0, 0);
    for (int j = 0; j < repeat; ++j) {
      auto z = grad.Read(b, first + j, t, d);
      g.x += z.x;
      g.y += z.y;
    }
  }
  if (h < heads + groups) {
    g = Rotate(g.x, g.y, freq[t * width + d], -freq[t * width + d + 1]);
  }
  dx[i] = g.x;
  dx[i + 1] = g.y;
}

auto Stream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

Tensors RotaryPackedForward(std::shared_ptr<Tensor> packed,
                            std::shared_ptr<Tensor> freq, int heads, int groups,
                            int width) {
  auto device = packed->GetDevice();
  auto time = packed->Dims()[1];
  std::vector<int64_t> shape{packed->Dims()[0], heads, time, width};
  auto q = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  auto k = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  auto v = std::make_shared<Tensor>(shape, packed->Dtype(), device);
  auto launch = [&]<class T>() {
    RotatePackedHeads<<<(q->NumElements() + 511) / 512, 256, 0,
                        Stream(device)>>>(
        static_cast<const T *>(packed->DataPtr()),
        static_cast<const float *>(freq->DataPtr()),
        static_cast<float *>(q->DataPtr()), static_cast<float *>(k->DataPtr()),
        static_cast<T *>(v->DataPtr()), q->NumElements(), heads, groups, time,
        width);
  };
  if (packed->Dtype() == DataType::kFLOAT32)
    launch.template operator()<float>();
  else
    launch.template operator()<__nv_bfloat16>();
  CUDA_CHECK(cudaGetLastError());
  return {q, k, v};
}

std::shared_ptr<Tensor> RotaryPackedBackward(Tensors grads,
                                             std::shared_ptr<Tensor> freq,
                                             int heads, int groups, int width) {
  auto device = freq->GetDevice();
  auto time = grads.at(0)->Dims()[2];
  std::vector<int64_t> shape{grads[0]->Dims()[0], time,
                             (heads + 2 * groups) * width};
  auto out = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  auto arg = [&](int i) {
    const auto &x = grads.at(i);
    CHECK(x->Dtype() == DataType::kFLOAT32 && x->Dims() == grads[0]->Dims());
    auto &s = x->Strides();
    return HeadGrad{static_cast<const float *>(x->DataPtr()), s[0], s[1], s[2],
                    s[3]};
  };
  PackedHeadGrad<<<(out->NumElements() + 511) / 512, 256, 0, Stream(device)>>>(
      arg(0), arg(1), arg(2), static_cast<const float *>(freq->DataPtr()),
      static_cast<float *>(out->DataPtr()), out->NumElements(), heads, groups,
      time, width);
  CUDA_CHECK(cudaGetLastError());
  return out;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryPackedForward,
                infini_train::kernels::cuda::RotaryPackedForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryPackedBackward,
                infini_train::kernels::cuda::RotaryPackedBackward)
