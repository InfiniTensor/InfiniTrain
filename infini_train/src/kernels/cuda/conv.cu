#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/cuda/vision_common.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace vision;
using Dims = std::vector<int64_t>;

struct Geometry {
  int64_t n, ci, co, h, w, oh, ow, kh, kw, sh, sw, ph, pw, ig, og;
};

Geometry Shape(const TensorPtr &x, const TensorPtr &w, const Dims &stride,
               const Dims &pad, int64_t groups) {
  CHECK(x);
  Check(x, x->GetDevice(), 4);
  Check(w, x->GetDevice(), 4);
  CHECK_EQ(stride.size(), 2);
  CHECK_EQ(pad.size(), 2);
  const auto &a = x->Dims(), &b = w->Dims();
  CHECK_GT(groups, 0);
  CHECK_EQ(a[1] % groups, 0);
  CHECK_EQ(b[0] % groups, 0);
  CHECK_EQ(b[1], a[1] / groups);
  for (int i = 0; i < 2; ++i) {
    CHECK_GT(stride[i], 0);
    CHECK_GE(pad[i], 0);
    CHECK_GE(a[i + 2] + 2 * pad[i], b[i + 2]);
  }
  return {a[0],
          a[1],
          b[0],
          a[2],
          a[3],
          (a[2] + 2 * pad[0] - b[2]) / stride[0] + 1,
          (a[3] + 2 * pad[1] - b[3]) / stride[1] + 1,
          b[2],
          b[3],
          stride[0],
          stride[1],
          pad[0],
          pad[1],
          b[1],
          b[0] / groups};
}

Dims Output(Geometry g) { return {g.n, g.co, g.oh, g.ow}; }

__device__ bool Inside(int64_t i, int64_t size) { return i >= 0 && i < size; }

__global__ void Forward(Geometry g, const float *x, const float *w,
                        const float *bias, float *y, int64_t count) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t ox = i % g.ow, oy = (i / g.ow) % g.oh;
  const int64_t o = (i / (g.oh * g.ow)) % g.co, n = i / (g.oh * g.ow * g.co);
  const int64_t first = (o / g.og) * g.ig;
  float sum = 0;
  for (int64_t c = 0; c < g.ig; ++c)
    for (int64_t ky = 0; ky < g.kh; ++ky)
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t iy = oy * g.sh - g.ph + ky, ix = ox * g.sw - g.pw + kx;
        if (Inside(iy, g.h) && Inside(ix, g.w))
          sum = fmaf(x[((n * g.ci + first + c) * g.h + iy) * g.w + ix],
                     w[((o * g.ig + c) * g.kh + ky) * g.kw + kx], sum);
      }
  y[i] = sum + (bias ? bias[o] : 0.0f);
}

__global__ void InputGrad(Geometry g, const float *dy, const float *w,
                          float *dx, int64_t count) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t ix = i % g.w, iy = (i / g.w) % g.h;
  const int64_t c = (i / (g.h * g.w)) % g.ci, n = i / (g.h * g.w * g.ci);
  const int64_t first = (c / g.ig) * g.og;
  float sum = 0;
  for (int64_t o = first; o < first + g.og; ++o)
    for (int64_t ky = 0; ky < g.kh; ++ky)
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const auto yy = iy + g.ph - ky, xx = ix + g.pw - kx;
        if (yy < 0 || xx < 0 || yy % g.sh || xx % g.sw) continue;
        const auto oy = yy / g.sh, ox = xx / g.sw;
        if (Inside(oy, g.oh) && Inside(ox, g.ow))
          sum = fmaf(dy[((n * g.co + o) * g.oh + oy) * g.ow + ox],
                     w[((o * g.ig + c % g.ig) * g.kh + ky) * g.kw + kx], sum);
      }
  dx[i] = sum;
}

template <bool Bias>
__global__ void ParamGrad(Geometry g, const float *dy, const float *x,
                          float *dw) {
  __shared__ float shared[kThreads];
  const int64_t i = blockIdx.x;
  const int64_t kx = i % g.kw, ky = (i / g.kw) % g.kh;
  const int64_t o = Bias ? i : i / (g.kw * g.kh * g.ig);
  const int64_t c = (o / g.og) * g.ig + (i / (g.kw * g.kh)) % g.ig;
  float sum = 0;
  for (int64_t j = threadIdx.x; j < g.n * g.oh * g.ow; j += blockDim.x) {
    const int64_t ox = j % g.ow, oy = (j / g.ow) % g.oh, n = j / (g.oh * g.ow);
    const float d = dy[((n * g.co + o) * g.oh + oy) * g.ow + ox];
    if constexpr (Bias) {
      sum += d;
    } else {
      const int64_t iy = oy * g.sh - g.ph + ky, ix = ox * g.sw - g.pw + kx;
      if (Inside(iy, g.h) && Inside(ix, g.w))
        sum = fmaf(x[((n * g.ci + c) * g.h + iy) * g.w + ix], d, sum);
    }
  }
  const float value = Sum(sum, shared);
  if (!threadIdx.x) dw[i] = value;
}
}  // namespace

TensorPtr Conv2dForward(const TensorPtr &x, const TensorPtr &w,
                        const TensorPtr &b, const Dims &stride, const Dims &pad,
                        int64_t groups) {
  auto g = Shape(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  if (b) {
    Check(b, device, 1);
    CHECK_EQ(b->Dims()[0], g.co);
  }
  core::DeviceGuard guard(device);
  auto y = std::make_shared<Tensor>(Output(g), DataType::kFLOAT32, device);
  Forward<<<Blocks(y->NumElements()), kThreads, 0, Stream(device)>>>(
      g, Data(x), Data(w), Data(b), Data(y), y->NumElements());
  CheckLaunch();
  return y;
}

TensorPtr Conv2dBackwardInput(const TensorPtr &dy, const TensorPtr &w,
                              const TensorPtr &x, const Dims &stride,
                              const Dims &pad, int64_t groups) {
  auto g = Shape(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  Check(dy, device, 4);
  CHECK(dy->Dims() == Output(g));
  core::DeviceGuard guard(device);
  auto dx = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, device);
  InputGrad<<<Blocks(dx->NumElements()), kThreads, 0, Stream(device)>>>(
      g, Data(dy), Data(w), Data(dx), dx->NumElements());
  CheckLaunch();
  return dx;
}

TensorPtr Conv2dBackwardWeight(const TensorPtr &dy, const TensorPtr &x,
                               const TensorPtr &w, const Dims &stride,
                               const Dims &pad, int64_t groups) {
  auto g = Shape(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  Check(dy, device, 4);
  CHECK(dy->Dims() == Output(g));
  core::DeviceGuard guard(device);
  auto dw = std::make_shared<Tensor>(w->Dims(), DataType::kFLOAT32, device);
  ParamGrad<false><<<dw->NumElements(), kThreads, 0, Stream(device)>>>(
      g, Data(dy), Data(x), Data(dw));
  CheckLaunch();
  return dw;
}

TensorPtr Conv2dBackwardBias(const TensorPtr &dy) {
  CHECK(dy);
  const auto device = dy->GetDevice();
  Check(dy, device, 4);
  const auto &d = dy->Dims();
  Geometry g{};
  g.n = d[0];
  g.co = d[1];
  g.oh = d[2];
  g.ow = d[3];
  g.kh = g.kw = g.ig = g.og = 1;
  core::DeviceGuard guard(device);
  auto db = std::make_shared<Tensor>(Dims{g.co}, DataType::kFLOAT32, device);
  ParamGrad<true>
      <<<g.co, kThreads, 0, Stream(device)>>>(g, Data(dy), nullptr, Data(db));
  CheckLaunch();
  return db;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_VISION(name)                                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, name, \
                  infini_train::kernels::cuda::name)
REGISTER_VISION(Conv2dForward)
REGISTER_VISION(Conv2dBackwardInput)
REGISTER_VISION(Conv2dBackwardWeight)
REGISTER_VISION(Conv2dBackwardBias)
#undef REGISTER_VISION
