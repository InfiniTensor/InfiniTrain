#include <stdint.h>

#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/vision_common.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace vision;
using Triple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;
using Dims = std::vector<int64_t>;

__device__ int64_t Offset(int64_t i, int64_t c, int64_t channels, int64_t hw) {
  return ((i / hw) * channels + c) * hw + i % hw;
}

__global__ void NormForward(const float *x, const float *weight,
                            const float *bias, float *running_mean,
                            float *running_var, float *y, float *mean,
                            float *inv, int64_t channels, int64_t hw, int64_t n,
                            bool training, float momentum, float eps) {
  __shared__ float scratch[kThreads];
  const int64_t c = blockIdx.x;
  float m, v;
  if (training) {
    float sum = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x)
      sum += x[Offset(i, c, channels, hw)];
    m = Sum(sum, scratch) / static_cast<float>(n);
    sum = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
      const float delta = x[Offset(i, c, channels, hw)] - m;
      sum = fmaf(delta, delta, sum);
    }
    const float square = Sum(sum, scratch);
    v = square / static_cast<float>(n);
    if (running_mean && !threadIdx.x) {
      running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * m;
      running_var[c] = (1.0f - momentum) * running_var[c] +
                       momentum * (square / static_cast<float>(n - 1));
    }
  } else {
    m = running_mean[c];
    v = running_var[c];
  }
  const float r = rsqrtf(v + eps);
  if (!threadIdx.x) {
    mean[c] = m;
    inv[c] = r;
  }
  const float w = weight ? weight[c] : 1.0f, b = bias ? bias[c] : 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    const auto j = Offset(i, c, channels, hw);
    y[j] = ((x[j] - m) * r) * w + b;
  }
}

__global__ void NormBackward(const float *dy, const float *x,
                             const float *weight, const float *mean,
                             const float *inv, float *dx, float *dw, float *db,
                             int64_t channels, int64_t hw, int64_t n,
                             bool training) {
  __shared__ float scratch[kThreads];
  const int64_t c = blockIdx.x;
  const float m = mean[c], r = inv[c];
  float ds = 0, gs = 0;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    const auto j = Offset(i, c, channels, hw);
    ds += dy[j];
    gs = fmaf(dy[j], (x[j] - m) * r, gs);
  }
  ds = Sum(ds, scratch);
  gs = Sum(gs, scratch);
  if (!threadIdx.x && dw) {
    dw[c] = gs;
    db[c] = ds;
  }
  const float factor = r * (weight ? weight[c] : 1.0f);
  const float ds_mean = ds / static_cast<float>(n);
  const float gs_mean = gs / static_cast<float>(n);
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    const auto j = Offset(i, c, channels, hw);
    dx[j] = factor *
            (training ? dy[j] - ds_mean - ((x[j] - m) * r) * gs_mean : dy[j]);
  }
}
void Channel(const TensorPtr &x, Device d, int64_t c) {
  if (x) {
    Check(x, d, 1);
    CHECK_EQ(x->Dims()[0], c);
  }
}
}  // namespace

Triple BatchNorm2dForward(const TensorPtr &x, const TensorPtr &weight,
                          const TensorPtr &bias, const TensorPtr &running_mean,
                          const TensorPtr &running_var, bool training,
                          float momentum, float eps) {
  CHECK(x);
  const auto d = x->GetDevice();
  Check(x, d, 4);
  const auto &a = x->Dims();
  const auto c = a[1], hw = a[2] * a[3], n = a[0] * hw;
  CHECK_EQ(bool(weight), bool(bias));
  CHECK_EQ(bool(running_mean), bool(running_var));
  if (training) {
    CHECK_GT(n, 1);
  } else {
    CHECK(running_mean);
  }
  Channel(weight, d, c);
  Channel(bias, d, c);
  Channel(running_mean, d, c);
  Channel(running_var, d, c);
  core::DeviceGuard guard(d);
  auto y = std::make_shared<Tensor>(a, DataType::kFLOAT32, d);
  auto mean = std::make_shared<Tensor>(Dims{c}, DataType::kFLOAT32, d);
  auto inv = std::make_shared<Tensor>(Dims{c}, DataType::kFLOAT32, d);
  NormForward<<<c, kThreads, 0, Stream(d)>>>(
      Data(x), Data(weight), Data(bias), Data(running_mean), Data(running_var),
      Data(y), Data(mean), Data(inv), c, hw, n, training, momentum, eps);
  CheckLaunch();
  return {y, mean, inv};
}

Triple BatchNorm2dBackward(const TensorPtr &dy, const TensorPtr &x,
                           const TensorPtr &weight, const TensorPtr &bias,
                           const TensorPtr &mean, const TensorPtr &inv,
                           bool training, float /*eps*/) {
  CHECK(x);
  const auto d = x->GetDevice();
  Check(x, d, 4);
  Check(dy, d, 4);
  const auto &a = x->Dims();
  CHECK(dy->Dims() == a);
  const auto c = a[1], hw = a[2] * a[3], n = a[0] * hw;
  CHECK(mean && inv);
  CHECK_EQ(bool(weight), bool(bias));
  Channel(weight, d, c);
  Channel(bias, d, c);
  Channel(mean, d, c);
  Channel(inv, d, c);
  core::DeviceGuard guard(d);
  auto dx = std::make_shared<Tensor>(a, DataType::kFLOAT32, d);
  TensorPtr dw, db;
  if (weight) {
    dw = std::make_shared<Tensor>(Dims{c}, DataType::kFLOAT32, d);
    db = std::make_shared<Tensor>(Dims{c}, DataType::kFLOAT32, d);
  }
  NormBackward<<<c, kThreads, 0, Stream(d)>>>(
      Data(dy), Data(x), Data(weight), Data(mean), Data(inv), Data(dx),
      Data(dw), Data(db), c, hw, n, training);
  CheckLaunch();
  return {dx, dw, db};
}

__global__ void IncrementNumBatchesTrackedKernel(int64_t *value) {
  *value += 1;
}

// num_batches_tracked is an integer scalar buffer updated once per training
// forward; it has no gradient, so it is a plain kernel rather than a Function.
void IncrementNumBatchesTracked(
    const std::shared_ptr<Tensor> &num_batches_tracked) {
  CHECK(num_batches_tracked != nullptr)
      << "IncrementNumBatchesTracked: buffer must not be null";
  CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
      << "IncrementNumBatchesTracked: buffer must be int64";
  CHECK_EQ(num_batches_tracked->NumElements(), 1)
      << "IncrementNumBatchesTracked: buffer must hold exactly one value";

  auto device = num_batches_tracked->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  IncrementNumBatchesTrackedKernel<<<1, 1, 0, cuda_stream>>>(
      static_cast<int64_t *>(num_batches_tracked->DataPtr()));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(IncrementNumBatchesTracked)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
