#include <stdint.h>

#include <cstddef>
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

#include "infini_train/src/kernels/output.h"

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
    CHECK(input->Dims() == base_dims);
    CHECK(input->Dtype() == dtype);
  }

  std::vector<int64_t> output_dims = base_dims;
  output_dims.insert(output_dims.begin() + dim, inputs.size());

  auto output = std::make_shared<Tensor>(output_dims, dtype);

  const int64_t outer_size =
      std::accumulate(output_dims.begin(), output_dims.begin() + dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(output_dims.begin() + dim + 1, output_dims.end(), 1LL,
                      std::multiplies<int64_t>());
  const size_t block = inner_size * kDataTypeToSize.at(dtype);
  WriteOutput(*output, [&](void *ptr) {
    auto *dst = static_cast<std::byte *>(ptr);
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto input = ReadDense(inputs[i].get());
      const auto *src = static_cast<const std::byte *>(input.data);
      if (!block) continue;
      for (int64_t n = 0; n < outer_size; ++n)
        std::memcpy(dst + (n * inputs.size() + i) * block, src + n * block,
                    block);
    }
  });

  return output;
}

std::vector<std::shared_ptr<Tensor>> StackBackward(
    const std::vector<int64_t> &input_dims, int64_t dim,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &grad_dims = grad_output->Dims();
  int64_t actual_dim = dim < 0 ? dim + grad_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, grad_dims.size());

  const int64_t num_inputs = grad_dims[actual_dim];
  std::vector<std::shared_ptr<Tensor>> grads;

  std::vector<int64_t> out_dims = grad_dims;
  out_dims.erase(out_dims.begin() + actual_dim);  // remove stack dim

  const int64_t outer_size =
      std::accumulate(out_dims.begin(), out_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(out_dims.begin() + actual_dim, out_dims.end(), 1LL,
                      std::multiplies<int64_t>());

  CHECK(input_dims == out_dims);
  const auto dtype = grad_output->Dtype();
  const size_t block = inner_size * kDataTypeToSize.at(dtype);
  const auto read = ReadDense(grad_output.get());
  const auto *src = static_cast<const std::byte *>(read.data);
  for (int64_t i = 0; i < num_inputs; ++i) {
    auto grad = std::make_shared<Tensor>(input_dims, dtype);
    WriteOutput(*grad, [&](void *ptr) {
      auto *dst = static_cast<std::byte *>(ptr);
      if (!block) return;
      for (int64_t n = 0; n < outer_size; ++n)
        std::memcpy(dst + n * block, src + (n * num_inputs + i) * block, block);
    });
    grads.push_back(grad);
  }

  return grads;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_STACK_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_STACK_KERNEL(StackForward)
REGISTER_CPU_STACK_KERNEL(StackBackward)

#undef REGISTER_CPU_STACK_KERNEL
