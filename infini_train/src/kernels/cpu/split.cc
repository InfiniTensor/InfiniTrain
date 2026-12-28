#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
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

namespace infini_train::kernels::cpu {
namespace {
// Copy a block of a contiguous tensor along dim. Offsets are in bytes.
void CopySplitBlock(const Tensor &src, Tensor &dst, int dim, int64_t src_start,
                    int64_t dst_start, int64_t length) {
  CHECK(src.Dtype() == dst.Dtype());
  if (src.NumElements() == 0 || dst.NumElements() == 0) {
    return;
  }
  const auto &dims = src.Dims();
  const size_t outer = std::accumulate(dims.begin(), dims.begin() + dim,
                                       size_t{1}, std::multiplies<size_t>());
  const size_t row_bytes = std::accumulate(dims.begin() + dim + 1, dims.end(),
                                           kDataTypeToSize.at(src.Dtype()),
                                           std::multiplies<size_t>());
  const auto *from = static_cast<const uint8_t *>(src.DataPtr());
  auto *to = static_cast<uint8_t *>(dst.DataPtr());
  for (size_t n = 0; n < outer; ++n) {
    memcpy(to + (n * dst.Dims()[dim] + dst_start) * row_bytes,
           from + (n * dims[dim] + src_start) * row_bytes, length * row_bytes);
  }
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto &input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int64_t start = 0; start < input_dims[dim]; start += split_size) {
    auto output_dims = input_dims;
    output_dims[dim] = std::min(split_size, input_dims[dim] - start);
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(),
                                           input->GetDevice());
    CopySplitBlock(*input, *output, dim, start, 0, output_dims[dim]);
    outputs.push_back(std::move(output));
  }
  return outputs;
}

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  CHECK_LT(dim, input_dims.size());
  CHECK_EQ(grad_outputs.size(),
           (input_dims[dim] + split_size - 1) / split_size);

  CHECK(!grad_outputs.empty());
  const auto &first = grad_outputs.front();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, first->Dtype(), first->GetDevice());
  for (int64_t start = 0, idx = 0; start < input_dims[dim];
       start += split_size, ++idx) {
    auto output_dims = input_dims;
    output_dims[dim] = std::min(split_size, input_dims[dim] - start);
    const auto &grad_output = grad_outputs[idx];
    CHECK(output_dims == grad_output->Dims());
    CopySplitBlock(*grad_output, *grad_input, dim, 0, start, output_dims[dim]);
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SPLIT_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SPLIT_KERNEL(SplitForward)
REGISTER_CPU_SPLIT_KERNEL(SplitBackward)

#undef REGISTER_CPU_SPLIT_KERNEL
