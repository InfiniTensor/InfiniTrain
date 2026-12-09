#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train::kernels::cpu {
std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
  if (split_size <= 0) {
    throw std::invalid_argument("SplitForward: split_size must be > 0");
  }
  const auto &input_dims = input->Dims();
  const int64_t ndim = static_cast<int64_t>(input_dims.size());
  if (dim < 0) {
    dim += static_cast<int>(ndim);
  }
  if (dim < 0 || dim >= ndim) {
    throw std::out_of_range("SplitForward: dimension out of range");
  }

  const auto &in_strides = input->Strides();
  const int64_t elem_size =
      static_cast<int64_t>(kDataTypeToSize.at(input->Dtype()));
  const int64_t dim_size = input_dims[dim];

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int64_t start = 0; start < dim_size; start += split_size) {
    auto output_dims = input_dims;
    const int64_t len = std::min(split_size, dim_size - start);
    output_dims[dim] = len;
    const int64_t byte_offset =
        (len > 0) ? (start * in_strides[dim] * elem_size) : 0;
    outputs.push_back(std::make_shared<Tensor>(
        *input, static_cast<size_t>(byte_offset), output_dims, in_strides));
  }
  return outputs;
}

std::shared_ptr<Tensor> SplitBackward(
    const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GT(split_size, 0);
  if (dim < 0) {
    dim += static_cast<int>(input_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());
  CHECK_EQ(grad_outputs.size(),
           (input_dims[dim] + split_size - 1) / split_size);

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0);
  for (int64_t start = 0, idx = 0; start < input_dims[dim];
       start += split_size, ++idx) {
    auto output_dims = input_dims;
    output_dims[dim] = std::min(split_size, input_dims[dim] - start);
    const auto grad_output = common::EnsureContiguousWithFeedback(
        grad_outputs[idx], "CpuSplitBackward", "non_contiguous_grad_output");
    for (int dim_idx = 0; dim_idx < grad_input->Dims().size(); ++dim_idx) {
      CHECK_EQ(output_dims[dim_idx], grad_output->Dims()[dim_idx]);
    }
    const int64_t N =
        std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                        std::multiplies<int64_t>());
    const int64_t W =
        std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                        std::multiplies<int64_t>());
    for (int64_t n = 0; n < N; ++n) {
      // grad_input[0:N, start:end, 0:W] = grad_output[0:N, :, 0:W]
      const int64_t H_in = input_dims[dim];
      const int64_t H_out = output_dims[dim];
      const int64_t end = std::min(start + split_size, input_dims[dim]);
      memcpy(static_cast<float *>(grad_input->DataPtr()) + n * H_in * W +
                 start * W,
             static_cast<const float *>(grad_output->DataPtr()) + n * H_out * W,
             (end - start) * W * sizeof(float));
    }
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
