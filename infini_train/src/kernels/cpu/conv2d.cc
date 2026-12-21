#include <cstdint>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/conv2d_direct.h"

#ifdef USE_VISION_ONEDNN
#include "infini_train/src/kernels/cpu/vision_onednn.h"
#endif

namespace infini_train::kernels::cpu {
using conv2d::Direction;
using conv2d::Shape;

template <Direction D>
void Direct(Shape s, int64_t count, const float *a, const float *b,
            const float *bias, float *output, Device device) {
#ifdef USE_VISION_ONEDNN
  if constexpr (D != Direction::kBias) {
    if (vision_dnn::Enabled() && !bias &&
        vision_dnn::Convolve(s, D, a, b, output))
      return;
  }
#endif
#ifdef USE_OMP
#pragma omp parallel for if (count >= 1024)
#endif
  for (int64_t i = 0; i < count; ++i) {
    output[i] = conv2d::Element<D>(s, i, a, b, bias);
  }
}
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dForward,
                Direct<Direction::kForward>)
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dInput,
                Direct<Direction::kInput>)
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dWeight,
                Direct<Direction::kWeight>)
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dBias, Direct<Direction::kBias>)
}  // namespace infini_train::kernels::cpu
