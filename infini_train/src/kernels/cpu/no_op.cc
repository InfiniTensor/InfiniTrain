#include <stdint.h>

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  return Tensor::MakeViewNoGrad(input, dims);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  return Tensor::MakeViewNoGrad(grad_output, dims);
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CPU_NO_OP_KERNEL
