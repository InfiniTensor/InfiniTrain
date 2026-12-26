#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/transform_common.h"

namespace infini_train::kernels::cpu {
std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor>& input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto& input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());
  if (input_dims[dim] == 0) {
    return {std::make_shared<Tensor>(input_dims, input->Dtype(),
                                     input->GetDevice())};
  }

  const auto bytes = kDataTypeToSize.at(input->Dtype());
  const auto outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const auto inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const auto* src = static_cast<const std::byte*>(input->DataPtr());

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int64_t start = 0; start < input_dims[dim];) {
    const auto width = std::min(split_size, input_dims[dim] - start);
    auto output_dims = input_dims;
    output_dims[dim] = width;
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(),
                                           input->GetDevice());
    auto* dst = static_cast<std::byte*>(output->DataPtr());
    if (outer > 0 && width > 0 && inner > 0) {
      for (int64_t n = 0; n < outer; ++n) {
        std::memcpy(dst + n * width * inner * bytes,
                    src + (n * input_dims[dim] + start) * inner * bytes,
                    width * inner * bytes);
      }
    }
    outputs.push_back(std::move(output));
    start += width;
  }
  return outputs;
}

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t>& input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs) {
  return JoinSplitGradients(input_dims, split_size, dim, grad_outputs);
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SPLIT_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, false, false)

REGISTER_CPU_SPLIT_KERNEL(SplitForward)
REGISTER_CPU_SPLIT_KERNEL(SplitBackward)

#undef REGISTER_CPU_SPLIT_KERNEL
