#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <unordered_map>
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

  if (input->IsContiguous()) {
    // Dense layouts can be reinterpreted as a different shape without copying.
    return std::make_shared<Tensor>(*input, 0, dims);
  }

  // Strided layouts are gathered into a dense tensor, preserving the logical
  // row-major element order of the input.
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const auto *in_base = static_cast<const uint8_t *>(input->DataPtr());
  auto *out_base = static_cast<uint8_t *>(output->DataPtr());

  std::vector<int64_t> coord(in_dims.size(), 0);
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t in_offset = 0;
    for (size_t dim = 0; dim < in_dims.size(); ++dim) {
      in_offset += coord[dim] * in_strides[dim];
    }
    std::memcpy(out_base + static_cast<size_t>(idx) * elem_size,
                in_base + static_cast<size_t>(in_offset) * elem_size,
                elem_size);

    for (int64_t dim = static_cast<int64_t>(in_dims.size()) - 1; dim >= 0;
         --dim) {
      if (++coord[dim] < in_dims[dim]) {
        break;
      }
      coord[dim] = 0;
    }
  }
  return output;
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto num_elements =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, grad_output->NumElements());

  auto grad_input = std::make_shared<Tensor>(*grad_output, 0, dims);
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)

#undef REGISTER_CPU_NO_OP_KERNEL
