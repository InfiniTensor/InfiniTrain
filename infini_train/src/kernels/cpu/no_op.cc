#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  if (input->IsContiguous()) {
    return std::make_shared<Tensor>(*input, 0, input->Dims(), input->Strides());
  }
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto *in_bytes = static_cast<const uint8_t *>(input->DataPtr());
  auto *out_bytes = static_cast<uint8_t *>(output->DataPtr());
  const auto out_strides = Tensor::ComputeContiguousStrides(dims);
  const size_t ndim = dims.size();

  for (size_t linear = 0; linear < numel; ++linear) {
    int64_t rem = static_cast<int64_t>(linear);
    int64_t in_elem_offset = 0;
    for (size_t d = 0; d < ndim; ++d) {
      const int64_t coord = (out_strides[d] > 0) ? (rem / out_strides[d]) : 0;
      rem = (out_strides[d] > 0) ? (rem % out_strides[d]) : 0;
      in_elem_offset += coord * in_strides[d];
    }
    std::memcpy(out_bytes + linear * elem_size,
                in_bytes + in_elem_offset * static_cast<int64_t>(elem_size),
                elem_size);
  }
  return output;
}

std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(static_cast<int64_t>(input->NumElements()), num_elements);

  auto new_strides =
      Tensor::ComputeViewStrides(input->Dims(), input->Strides(), dims);
  if (!new_strides.has_value()) {
    throw std::runtime_error(
        "view size is not compatible with input tensor's size and stride "
        "(at least one dimension spans across two contiguous subspaces). "
        "Use .Reshape(...) or .Contiguous()->View(...) instead.");
  }
  return std::make_shared<Tensor>(*input, 0, dims, *new_strides);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, static_cast<int64_t>(grad_output->NumElements()));

  auto new_strides = Tensor::ComputeViewStrides(grad_output->Dims(),
                                                grad_output->Strides(), dims);
  if (new_strides.has_value()) {
    return std::make_shared<Tensor>(*grad_output, 0, dims, *new_strides);
  }
  auto contig = ContiguousForward(grad_output);
  return std::make_shared<Tensor>(*contig, 0, dims,
                                  Tensor::ComputeContiguousStrides(dims));
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)
REGISTER_CPU_NO_OP_KERNEL(ContiguousForward)

#undef REGISTER_CPU_NO_OP_KERNEL
