#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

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
    CHECK_LE(starts[i], ends[i]);
    CHECK_LE(0, steps[i]);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }

  auto new_tensor =
      std::make_shared<Tensor>(new_dims, input->Dtype(), input->GetDevice());
  if (new_tensor->NumElements() == 0) {
    return new_tensor;
  }

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  auto *dst_bytes = static_cast<uint8_t *>(new_tensor->DataPtr());
  const auto *src_bytes = static_cast<const uint8_t *>(input->DataPtr());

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
      std::memcpy(dst_bytes + static_cast<size_t>(dst_offset) * elem_size,
                  src_bytes + static_cast<size_t>(src_offset) * elem_size,
                  elem_size);
      return;
    }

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

void SliceBackwardScatterAdd(const std::shared_ptr<Tensor> &grad_output,
                             const std::shared_ptr<Tensor> &grad_input,
                             const std::vector<int64_t> &starts,
                             const std::vector<int64_t> &ends,
                             const std::vector<int64_t> &steps,
                             bool accumulate) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  const auto &dims = grad_input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  CHECK(grad_input->IsContiguous())
      << "CPU SliceBackwardScatterAdd requires contiguous grad_input.";

  if (grad_output->NumElements() == 0) {
    return;
  }

  const size_t ndim = dims.size();
  std::vector<int64_t> new_dims(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims[i] =
        ends[i] > starts[i] ? (ends[i] - starts[i] - 1) / steps[i] + 1 : 0;
  }
  CHECK(new_dims == grad_output->Dims());

  std::vector<int64_t> dst_strides(ndim, 1);
  for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
    dst_strides[static_cast<size_t>(i)] =
        dst_strides[static_cast<size_t>(i) + 1] *
        dims[static_cast<size_t>(i) + 1];
  }
  std::vector<int64_t> out_linear_strides(ndim, 1);
  for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
    out_linear_strides[static_cast<size_t>(i)] =
        out_linear_strides[static_cast<size_t>(i) + 1] *
        new_dims[static_cast<size_t>(i) + 1];
  }
  const auto &src_strides = grad_output->Strides();
  const int64_t total_elements =
      static_cast<int64_t>(grad_output->NumElements());

  if (!accumulate) {
    const size_t elem_size = kDataTypeToSize.at(grad_output->Dtype());
    auto *dst_bytes = static_cast<uint8_t *>(grad_input->DataPtr());
    const auto *src_bytes = static_cast<const uint8_t *>(grad_output->DataPtr());
    for (int64_t out_idx = 0; out_idx < total_elements; ++out_idx) {
      int64_t rem = out_idx;
      int64_t src_off = 0;
      int64_t dst_off = 0;
      for (size_t i = 0; i < ndim; ++i) {
        int64_t c = rem / out_linear_strides[i];
        rem -= c * out_linear_strides[i];
        src_off += c * src_strides[i];
        dst_off += (starts[i] + c * steps[i]) * dst_strides[i];
      }
      std::memcpy(dst_bytes + static_cast<size_t>(dst_off) * elem_size,
                  src_bytes + static_cast<size_t>(src_off) * elem_size,
                  elem_size);
    }
  } else {
    core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
        grad_output->Dtype(),
        [&]<typename T>() {
          const auto *src = static_cast<const T *>(grad_output->DataPtr());
          auto *dst = static_cast<T *>(grad_input->DataPtr());
          for (int64_t out_idx = 0; out_idx < total_elements; ++out_idx) {
            int64_t rem = out_idx;
            int64_t src_off = 0;
            int64_t dst_off = 0;
            for (size_t i = 0; i < ndim; ++i) {
              int64_t c = rem / out_linear_strides[i];
              rem -= c * out_linear_strides[i];
              src_off += c * src_strides[i];
              dst_off += (starts[i] + c * steps[i]) * dst_strides[i];
            }
            if constexpr (!std::is_integral_v<T> &&
                          !std::is_same_v<T, float> &&
                          !std::is_same_v<T, double>) {
              float acc = common::cpu::Cast<float>(dst[dst_off]) +
                          common::cpu::Cast<float>(src[src_off]);
              dst[dst_off] = common::cpu::Cast<T>(acc);
            } else {
              dst[dst_off] = dst[dst_off] + src[src_off];
            }
          }
        },
        "CPU SliceBackwardScatterAdd");
  }

  core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward",
                              !accumulate, 0,
                              accumulate ? "cpu_scatter_add"
                                         : "cpu_scatter_write");
}

std::shared_ptr<Tensor> SliceBackwardFused(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    const std::vector<int64_t> &parent_dims, int64_t slice_dim,
    const std::vector<int64_t> &starts, const std::vector<int64_t> &steps,
    bool is_interleaved) {
  CHECK(!grad_outputs.empty());
  auto grad_input = std::make_shared<Tensor>(
      parent_dims, grad_outputs[0]->Dtype(), grad_outputs[0]->GetDevice());
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }

  std::vector<int64_t> full_starts(parent_dims.size(), 0);
  std::vector<int64_t> full_ends = parent_dims;
  std::vector<int64_t> full_steps(parent_dims.size(), 1);
  const int64_t parent_d = parent_dims[static_cast<size_t>(slice_dim)];
  for (size_t i = 0; i < grad_outputs.size(); ++i) {
    full_starts[static_cast<size_t>(slice_dim)] = starts[i];
    full_steps[static_cast<size_t>(slice_dim)] = steps[i];
    if (is_interleaved) {
      full_ends[static_cast<size_t>(slice_dim)] = parent_d;
    } else {
      full_ends[static_cast<size_t>(slice_dim)] =
          starts[i] + grad_outputs[i]->Dims()[static_cast<size_t>(slice_dim)];
    }
    SliceBackwardScatterAdd(grad_outputs[i], grad_input, full_starts, full_ends,
                            full_steps, /*accumulate=*/false);
  }
  return grad_input;
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());

  auto new_tensor = std::make_shared<Tensor>(
      input->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  new_tensor->Fill(0.0);
  if (grad_output->NumElements() == 0) {
    return new_tensor;
  }

  SliceBackwardScatterAdd(grad_output, new_tensor, starts, ends, steps,
                          /*accumulate=*/false);
  return new_tensor;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SLICE_KERNEL(SliceForward)
REGISTER_CPU_SLICE_KERNEL(SliceBackward)
REGISTER_CPU_SLICE_KERNEL(SliceBackwardScatterAdd)
REGISTER_CPU_SLICE_KERNEL(SliceBackwardFused)

#undef REGISTER_CPU_SLICE_KERNEL
