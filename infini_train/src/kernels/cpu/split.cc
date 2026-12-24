#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/views.h"

namespace infini_train::kernels::cpu {
using views::SplitForward;

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK(!grad_outputs.empty());
  auto grad =
      std::make_shared<Tensor>(input_dims, grad_outputs.front()->Dtype());
  auto parts = SplitForward(grad, split_size, dim);
  CHECK_EQ(parts.size(), grad_outputs.size());
  for (size_t i = 0; i < parts.size(); ++i) parts[i]->CopyFrom(grad_outputs[i]);
  return grad;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SPLIT_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SPLIT_KERNEL(SplitForward)
REGISTER_CPU_SPLIT_KERNEL(SplitBackward)

#undef REGISTER_CPU_SPLIT_KERNEL
