#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/common/transform_common.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor>& input,
                                    const std::vector<int64_t>& dims) {
  return ReshapeContiguous(input, dims);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t>& dims,
    const std::shared_ptr<Tensor>& grad_output) {
  return ReshapeContiguous(grad_output, dims);
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, false, false)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CPU_NO_OP_KERNEL
