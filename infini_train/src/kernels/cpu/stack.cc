#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> StackForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  CHECK(!inputs.empty());

  const auto &base_dims = inputs[0]->Dims();
  const auto dtype = inputs[0]->Dtype();
  if (dim < 0) {
    dim += base_dims.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, base_dims.size());

  for (const auto &input : inputs) {
    if (input->Dims() != base_dims || input->Dtype() != dtype) {
      throw std::invalid_argument("Stack requires matching shapes and dtypes");
    }
  }

  std::vector<int64_t> output_dims = base_dims;
  output_dims.insert(output_dims.begin() + dim, inputs.size());

  auto output = std::make_shared<Tensor>(output_dims, dtype);
  if (!output->NumElements()) return output;

  const int64_t outer_size =
      std::accumulate(output_dims.begin(), output_dims.begin() + dim,
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(output_dims.begin() + dim + 1, output_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const size_t block_bytes = inner_size * kDataTypeToSize.at(dtype);
  auto *dst = static_cast<std::byte *>(output->DataPtr());

  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto *src = static_cast<const std::byte *>(inputs[i]->DataPtr());
    for (int64_t n = 0; n < outer_size; ++n) {
      std::memcpy(dst + (n * inputs.size() + i) * block_bytes,
                  src + n * block_bytes, block_bytes);
    }
  }

  return output;
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &grad_dims = grad_output->Dims();
  int64_t actual_dim = dim < 0 ? dim + grad_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, grad_dims.size());

  const auto dtype = grad_output->Dtype();
  const int64_t num_inputs = grad_dims[actual_dim];
  auto out_dims = grad_dims;
  out_dims.erase(out_dims.begin() + actual_dim);
  if (out_dims != input_dims) {
    throw std::invalid_argument("StackBackward input shape mismatch");
  }
  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(num_inputs);
  for (int64_t i = 0; i < num_inputs; ++i) {
    grads.push_back(std::make_shared<Tensor>(input_dims, dtype));
  }
  if (!grad_output->NumElements()) return grads;

  const int64_t outer_size =
      std::accumulate(out_dims.begin(), out_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(out_dims.begin() + actual_dim, out_dims.end(), int64_t{1},
                      std::multiplies<int64_t>());

  const size_t block_bytes = inner_size * kDataTypeToSize.at(dtype);
  const auto *src = static_cast<const std::byte *>(grad_output->DataPtr());
  for (int64_t i = 0; i < num_inputs; ++i) {
    auto *dst = static_cast<std::byte *>(grads[i]->DataPtr());
    for (int64_t n = 0; n < outer_size; ++n) {
      std::memcpy(dst + n * block_bytes,
                  src + (n * num_inputs + i) * block_bytes, block_bytes);
    }
  }

  return grads;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_STACK_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, false, false)

REGISTER_CPU_STACK_KERNEL(StackForward)
REGISTER_CPU_STACK_KERNEL(StackBackward)

#undef REGISTER_CPU_STACK_KERNEL
