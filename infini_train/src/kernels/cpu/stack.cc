#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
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
  if (dim < 0) {
    dim += base_dims.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, base_dims.size());

  for (const auto &input : inputs) {
    CHECK(input->Dims() == base_dims);
    CHECK(input->Dtype() == DataType::kFLOAT32)
        << "CPU StackForward only supports float32 inputs";
  }

  std::vector<int64_t> output_dims = base_dims;
  output_dims.insert(output_dims.begin() + dim, inputs.size());

  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const int64_t outer_size =
      std::accumulate(output_dims.begin(), output_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(output_dims.begin() + dim + 1, output_dims.end(), 1,
                      std::multiplies<int64_t>());
  const size_t elem_size = sizeof(float);

  for (size_t i = 0; i < inputs.size(); ++i) {
    const float *src_ptr = static_cast<const float *>(inputs[i]->DataPtr());
    float *dst_ptr = static_cast<float *>(output->DataPtr());
    for (int64_t n = 0; n < outer_size; ++n) {
      float *dst_block = dst_ptr + (n * inputs.size() + i) * inner_size;
      const float *src_block = src_ptr + n * inner_size;
      memcpy(dst_block, src_block, inner_size * elem_size);
    }
  }

  return output;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_STACK_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_STACK_KERNEL(StackForward)

#undef REGISTER_CPU_STACK_KERNEL
