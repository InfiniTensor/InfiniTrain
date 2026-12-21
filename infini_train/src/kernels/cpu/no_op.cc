#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/common/views.h"

namespace infini_train::kernels::cpu {
using views::NoOpBackward;
using views::NoOpForward;
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CPU_NO_OP_KERNEL
