#include "infini_train/src/kernels/vision.h"

#include <cstdint>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

namespace infini_train::kernels::cpu {
namespace {
using vision::PoolShape;

void MaxPoolForward(PoolShape shape, int64_t count, const float *x, float *y,
                    int64_t *indices, Device) {
#ifdef USE_OMP
#pragma omp parallel for if (count >= 1024)
#endif
  for (int64_t i = 0; i < count; ++i)
    vision::MaxPoolForward(shape, i, x, y, indices);
}

void MaxPoolBackward(PoolShape shape, int64_t count, const float *dy,
                     const int64_t *indices, float *dx, Device) {
#ifdef USE_OMP
#pragma omp parallel for if (count >= 1024)
#endif
  for (int64_t i = 0; i < count; ++i)
    dx[i] = vision::MaxPoolBackward(shape, i, dy, indices);
}

void ReLU6Forward(int64_t count, const float *x, float *y, Device) {
#ifdef USE_OMP
#pragma omp parallel for if (count >= 1024)
#endif
  for (int64_t i = 0; i < count; ++i) y[i] = vision::ReLU6Forward(x[i]);
}

void ReLU6Backward(int64_t count, const float *y, const float *dy, float *dx,
                   Device) {
#ifdef USE_OMP
#pragma omp parallel for if (count >= 1024)
#endif
  for (int64_t i = 0; i < count; ++i)
    dx[i] = vision::ReLU6Backward(y[i], dy[i]);
}
}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dForward, MaxPoolForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dBackward, MaxPoolBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReLU6Forward, ReLU6Forward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReLU6Backward, ReLU6Backward)
}  // namespace infini_train::kernels::cpu
