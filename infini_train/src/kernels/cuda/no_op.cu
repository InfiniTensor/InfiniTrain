#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/common/transform_common.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels::cuda {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor>& input,
                                    const std::vector<int64_t>& dims) {
  return ReshapeContiguous(input, dims);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t>& dims,
    const std::shared_ptr<Tensor>& grad_output) {
  return ReshapeContiguous(grad_output, dims);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CUDA_NO_OP_KERNEL
