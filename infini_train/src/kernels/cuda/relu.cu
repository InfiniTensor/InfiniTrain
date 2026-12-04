#include <cstdint>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/cuda/vision_common.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace vision;
template <bool Clip>
__global__ void Activation(const float *x, const float *dy, float *out,
                           int64_t n) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  if (dy) {
    const bool blocked = v <= 0.0f || (Clip && v >= 6.0f);
    out[i] = blocked ? 0.0f : dy[i];
  } else {
    out[i] = v <= 0.0f ? 0.0f : (Clip && v >= 6.0f ? 6.0f : v);
  }
}

template <bool Clip>
TensorPtr Run(const TensorPtr &x, const TensorPtr &dy) {
  CHECK(x);
  const auto d = x->GetDevice();
  const auto n = x->NumElements();
  CHECK(d.IsCUDA() && x->Dtype() == DataType::kFLOAT32 && x->IsContiguous());
  if (dy) {
    CHECK(dy->Dims() == x->Dims() && dy->GetDevice() == d);
    CHECK(dy->Dtype() == DataType::kFLOAT32 && dy->IsContiguous());
  }
  core::DeviceGuard guard(d);
  auto y = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, d);
  if (n > 0) {
    Activation<Clip>
        <<<Blocks(n), kThreads, 0, Stream(d)>>>(Data(x), Data(dy), Data(y), n);
    CheckLaunch();
  }
  return y;
}
}  // namespace

TensorPtr ReLUForward(const TensorPtr &x) { return Run<false>(x, nullptr); }
TensorPtr ReLUBackward(const TensorPtr &dy, const TensorPtr &y) {
  return Run<false>(y, dy);
}
TensorPtr ReLU6Forward(const TensorPtr &x) { return Run<true>(x, nullptr); }
TensorPtr ReLU6Backward(const TensorPtr &dy, const TensorPtr &y) {
  return Run<true>(y, dy);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_VISION(name)                                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, name, \
                  infini_train::kernels::cuda::name)
REGISTER_VISION(ReLUForward)
REGISTER_VISION(ReLUBackward)
REGISTER_VISION(ReLU6Forward)
REGISTER_VISION(ReLU6Backward)
#undef REGISTER_VISION
