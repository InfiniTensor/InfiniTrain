#include <memory>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
__global__ void Update(float *p, const float *grad, float *velocity,
                       size_t count, bool first, float lr, float momentum,
                       float decay) {
  auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float d = decay == 0 ? grad[i] : __fmaf_rn(decay, p[i], grad[i]);
  if (velocity) {
    // Momentum scaling and addition round separately.
    if (!first) d = __fadd_rn(__fmul_rn(momentum, velocity[i]), d);
    velocity[i] = d;
  }
  p[i] = __fmaf_rn(-lr, d, p[i]);
}
void Step(std::shared_ptr<Tensor> p, std::shared_ptr<Tensor> grad,
          std::shared_ptr<Tensor> velocity, bool first, float lr,
          float momentum, float decay) {
  auto device = p->GetDevice();
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  auto count = p->NumElements();
  CHECK_EQ(count, grad->NumElements());
  if (!count) return;
  Update<<<(count + 255) / 256, 256, 0, stream>>>(
      static_cast<float *>(p->DataPtr()),
      static_cast<const float *>(grad->DataPtr()),
      velocity ? static_cast<float *>(velocity->DataPtr()) : nullptr, count,
      first, lr, momentum, decay);
  CHECK_EQ(cudaGetLastError(), cudaSuccess);
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, SGDFp32, Step)
}  // namespace
}  // namespace infini_train::kernels::cuda
