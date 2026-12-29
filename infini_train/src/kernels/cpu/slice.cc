#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  if (starts.size() != dims.size() || ends.size() != dims.size() ||
      steps.size() != dims.size()) {
    throw std::invalid_argument(
        "SliceForward: starts/ends/steps rank mismatch");
  }

  std::vector<int64_t> new_dims(dims.size());
  std::vector<int64_t> new_strides(dims.size());
  int64_t elem_offset = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (steps[i] <= 0) {
      throw std::invalid_argument("SliceForward: step must be positive");
    }
    if (starts[i] < 0 || ends[i] > dims[i] || starts[i] > ends[i]) {
      throw std::out_of_range("SliceForward: slice bounds out of range");
    }
    new_dims[i] = (ends[i] - starts[i] + steps[i] - 1) / steps[i];
    new_strides[i] = in_strides[i] * steps[i];
    if (new_dims[i] > 0) {
      elem_offset += starts[i] * in_strides[i];
    }
  }
  const int64_t elem_size =
      static_cast<int64_t>(kDataTypeToSize.at(input->Dtype()));
  const int64_t byte_offset = elem_offset * elem_size;
  if (byte_offset < 0) {
    throw std::out_of_range("SliceForward: negative byte offset");
  }
  return std::make_shared<Tensor>(*input, static_cast<size_t>(byte_offset),
                                  new_dims, new_strides);
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());

  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }

  auto grad_out_c =
      grad_output->IsContiguous()
          ? grad_output
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {grad_output->GetDevice().type(), "ContiguousForward"},
                grad_output);
  auto new_tensor = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  new_tensor->Fill(0.0);

  std::vector<int64_t> src_strides(dims.size());
  int64_t stride = 1;
  for (int i = src_strides.size() - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  std::vector<int64_t> dst_strides(new_dims.size());
  stride = 1;
  for (int i = dst_strides.size() - 1; i >= 0; --i) {
    dst_strides[i] = stride;
    stride *= new_dims[i];
  }

  std::vector<int64_t> dst_index(new_dims.size(), 0);
  std::vector<int64_t> src_index(dims.size(), 0);

  std::function<void(int)> recurse = [&](int d) {
    if (d == dims.size()) {
      int64_t src_offset = 0;
      int64_t dst_offset = 0;
      for (int i = dims.size() - 1; i >= 0; --i) {
        src_offset += src_index[i] * src_strides[i];
        dst_offset += dst_index[i] * dst_strides[i];
      }
      static_cast<float *>(new_tensor->DataPtr())[src_offset] =
          static_cast<const float *>(grad_out_c->DataPtr())[dst_offset];
      return;
    }

    // fill in the src_index and dst_index
    int64_t out_i = 0;
    for (int64_t i = starts[d]; i < ends[d]; i += steps[d]) {
      src_index[d] = i;
      dst_index[d] = out_i++;
      recurse(d + 1);
    }
  };

  recurse(0);
  return new_tensor;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SLICE_KERNEL(SliceForward)
REGISTER_CPU_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CPU_SLICE_KERNEL
