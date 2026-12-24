#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(input->NumElements(), num_elements);

  auto output = std::make_shared<Tensor>(*input, 0, dims);
  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, grad_output->NumElements());

  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims);
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CUDA_NO_OP_KERNEL
