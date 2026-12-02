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
std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto &input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int64_t start = 0; start < input_dims[dim];) {
    auto output_dims = input_dims;
    output_dims[dim] = std::min(split_size, input_dims[dim] - start);
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(),
                                           input->GetDevice());
    const auto width = kDataTypeToSize.at(input->Dtype());
    const int64_t N =
        std::accumulate(input_dims.begin(), input_dims.begin() + dim,
                        int64_t{1}, std::multiplies<int64_t>());
    const int64_t W =
        std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                        int64_t{1}, std::multiplies<int64_t>());
    for (int64_t n = 0; n < N; ++n) {
      // out[0:N, :, 0:W] = in[0:N, start:end, 0:W]
      const int64_t H_in = input_dims[dim];
      const int64_t H_out = output_dims[dim];
      if (W)
        memcpy(static_cast<char *>(output->DataPtr()) + n * H_out * W * width,
               static_cast<const char *>(input->DataPtr()) +
                   (n * H_in + start) * W * width,
               H_out * W * width);
    }
    start += output_dims[dim];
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
  CHECK_EQ(grad_outputs.size(), 1 + (input_dims[dim] - 1) / split_size);

  const auto dtype = grad_outputs.at(0)->Dtype();
  const auto width = kDataTypeToSize.at(dtype);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_outputs[0]->GetDevice());
  for (int64_t start = 0, idx = 0; start < input_dims[dim]; ++idx) {
    auto output_dims = input_dims;
    output_dims[dim] = std::min(split_size, input_dims[dim] - start);
    const auto &grad_output = grad_outputs[idx];
    CHECK(grad_output->Dtype() == dtype);
    for (int dim_idx = 0; dim_idx < grad_input->Dims().size(); ++dim_idx) {
      CHECK_EQ(output_dims[dim_idx], grad_output->Dims()[dim_idx]);
    }
    const int64_t N =
        std::accumulate(input_dims.begin(), input_dims.begin() + dim,
                        int64_t{1}, std::multiplies<int64_t>());
    const int64_t W =
        std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                        int64_t{1}, std::multiplies<int64_t>());
    for (int64_t n = 0; n < N; ++n) {
      // grad_input[0:N, start:end, 0:W] = grad_output[0:N, :, 0:W]
      const int64_t H_in = input_dims[dim];
      const int64_t H_out = output_dims[dim];
      if (W)
        memcpy(static_cast<char *>(grad_input->DataPtr()) +
                   (n * H_in + start) * W * width,
               static_cast<const char *>(grad_output->DataPtr()) +
                   n * H_out * W * width,
               H_out * W * width);
    }
    start += output_dims[dim];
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
