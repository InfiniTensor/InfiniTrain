#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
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
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());

  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_GE(starts[i], 0);
    CHECK_LE(starts[i], ends[i]);
    CHECK_LE(ends[i], dims[i]);
    CHECK_GT(steps[i], 0);
    const int64_t span = ends[i] - starts[i];
    new_dims.push_back(span == 0 ? 0 : 1 + (span - 1) / steps[i]);
  }

  auto new_tensor =
      std::make_shared<Tensor>(new_dims, input->Dtype(), input->GetDevice());
  if (new_tensor->NumElements() == 0) {
    return new_tensor;
  }
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());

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
  auto *dst_bytes = static_cast<char *>(new_tensor->DataPtr());
  const auto *src_bytes = static_cast<const char *>(input->DataPtr());

  std::function<void(int)> recurse = [&](int d) {
    if (d == dims.size()) {
      int64_t src_offset = 0;
      int64_t dst_offset = 0;
      for (int i = dims.size() - 1; i >= 0; --i) {
        src_offset += src_index[i] * src_strides[i];
        dst_offset += dst_index[i] * dst_strides[i];
      }
      std::memcpy(dst_bytes + dst_offset * elem_size,
                  src_bytes + src_offset * elem_size, elem_size);
      return;
    }

    // fill in the src_index and dst_index
    for (int64_t out_i = 0; out_i < new_dims[d]; ++out_i) {
      src_index[d] = starts[d] + out_i * steps[d];
      dst_index[d] = out_i;
      recurse(d + 1);
    }
  };

  recurse(0);
  return new_tensor;
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  CHECK(grad_output->Dtype() == input->Dtype());

  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_GE(starts[i], 0);
    CHECK_LE(starts[i], ends[i]);
    CHECK_LE(ends[i], dims[i]);
    CHECK_GT(steps[i], 0);
    const int64_t span = ends[i] - starts[i];
    new_dims.push_back(span == 0 ? 0 : 1 + (span - 1) / steps[i]);
  }
  CHECK(grad_output->Dims() == new_dims);

  auto new_tensor = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  if (new_tensor->SizeInBytes() > 0) {
    std::memset(new_tensor->DataPtr(), 0, new_tensor->SizeInBytes());
  }
  if (grad_output->NumElements() == 0) {
    return new_tensor;
  }
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());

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
  auto *dst_bytes = static_cast<char *>(new_tensor->DataPtr());
  const auto *src_bytes = static_cast<const char *>(grad_output->DataPtr());

  std::function<void(int)> recurse = [&](int d) {
    if (d == dims.size()) {
      int64_t src_offset = 0;
      int64_t dst_offset = 0;
      for (int i = dims.size() - 1; i >= 0; --i) {
        src_offset += src_index[i] * src_strides[i];
        dst_offset += dst_index[i] * dst_strides[i];
      }
      std::memcpy(dst_bytes + src_offset * elem_size,
                  src_bytes + dst_offset * elem_size, elem_size);
      return;
    }

    // fill in the src_index and dst_index
    for (int64_t out_i = 0; out_i < new_dims[d]; ++out_i) {
      src_index[d] = starts[d] + out_i * steps[d];
      dst_index[d] = out_i;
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
