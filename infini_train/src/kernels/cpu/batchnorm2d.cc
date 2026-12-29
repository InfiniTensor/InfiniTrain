#include "infini_train/src/kernels/batchnorm2d.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#ifdef USE_VISION_CPU_REFERENCE
#include "infini_train/src/kernels/cpu/vision_onednn.h"
#endif
namespace infini_train::kernels::cpu {
namespace {
struct Serial {
  static constexpr int id = 0, size = 1;
  double Sum(double value) const { return value; }
};
void Forward(bn::ForwardArgs a, Device device) {
#ifdef USE_VISION_CPU_REFERENCE
  if (vision_dnn::Enabled() && a.reserve && a.shape.spatial % 8 == 0) {
    vision_dnn::Normalize(a, device);
    return;
  }
#endif
#pragma omp parallel for
  for (int64_t c = 0; c < a.shape.channels; ++c) bn::Forward(a, c, Serial{});
}
void Backward(bn::BackwardArgs a, Device) {
#ifdef USE_VISION_CPU_REFERENCE
  if (a.reserve) {
    vision_dnn::NormalizeGrad(a);
    return;
  }
#endif
#pragma omp parallel for
  for (int64_t c = 0; c < a.shape.channels; ++c) bn::Backward(a, c, Serial{});
}
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dForward, Forward)
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dBackward, Backward)
}  // namespace
}  // namespace infini_train::kernels::cpu
