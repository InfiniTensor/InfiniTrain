#include <stdint.h>

#include <cstring>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }

  const auto &dims = input->Dims();
  const auto &input_strides = input->Strides();
  CHECK_EQ(dims.size(), input_strides.size());
  const size_t item_size = input->SizeInBytes() / input->NumElements();
  const auto *input_bytes = static_cast<const uint8_t *>(input->DataPtr());
  auto *output_bytes = static_cast<uint8_t *>(output->DataPtr());

  for (size_t output_index = 0; output_index < input->NumElements();
       ++output_index) {
    size_t remaining = output_index;
    size_t input_index = 0;
    for (size_t dim = dims.size(); dim > 0; --dim) {
      const auto index = remaining % static_cast<size_t>(dims[dim - 1]);
      remaining /= static_cast<size_t>(dims[dim - 1]);
      input_index += index * static_cast<size_t>(input_strides[dim - 1]);
    }
    std::memcpy(output_bytes + output_index * item_size,
                input_bytes + input_index * item_size, item_size);
  }
  return output;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONTIGUOUS_KERNEL(ContiguousForward)

#undef REGISTER_CPU_CONTIGUOUS_KERNEL
