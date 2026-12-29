#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  auto output = std::make_shared<Tensor>(*input, 0, dims);
  if (input->NumElements() != output->NumElements()) {
    throw std::invalid_argument("NoOpForward: element count mismatch");
  }
  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims);
  if (grad_input->NumElements() != grad_output->NumElements()) {
    throw std::invalid_argument("NoOpBackward: element count mismatch");
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CUDA_NO_OP_KERNEL
