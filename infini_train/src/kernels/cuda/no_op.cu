#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/common/views.h"

namespace infini_train::kernels::cuda {
using views::NoOpBackward;
using views::NoOpForward;
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CUDA_NO_OP_KERNEL
