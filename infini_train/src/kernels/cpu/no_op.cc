#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(input->NumElements(), num_elements);

  auto strides = input->ComputeViewStrides(dims);
  CHECK(strides.has_value());
  auto output = std::make_shared<Tensor>(*input, 0, dims, *strides);
  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, grad_output->NumElements());

  auto strides = grad_output->ComputeViewStrides(dims);
  CHECK(strides.has_value());
  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims, *strides);
  return grad_input;
}

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  if (input->IsContiguous()) {
    return input;
  }

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const auto element_size = kDataTypeToSize.at(input->Dtype());
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  const auto *src = static_cast<const uint8_t *>(input->DataPtr());
  auto *dst = static_cast<uint8_t *>(output->DataPtr());

  for (int64_t linear = 0; linear < input->NumElements(); ++linear) {
    int64_t remaining = linear;
    int64_t source_offset = 0;
    for (int64_t dim = static_cast<int64_t>(dims.size()) - 1; dim >= 0; --dim) {
      const int64_t coordinate = remaining % dims[dim];
      remaining /= dims[dim];
      source_offset += coordinate * strides[dim];
    }
    std::memcpy(dst + linear * element_size, src + source_offset * element_size,
                element_size);
  }
  return output;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)
REGISTER_CPU_NO_OP_KERNEL(ContiguousForward)

#undef REGISTER_CPU_NO_OP_KERNEL
