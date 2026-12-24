#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }

  if (tensor->IsContiguous()) {
    core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          auto data = reinterpret_cast<T *>(tensor->DataPtr());
          const T casted_value = scalar.to<T>();
          std::fill(data, data + num_elements, casted_value);
        },
        "CPU Fill");
    return;
  }

  // Non-contiguous in-place write directly into shared Storage (caller
  // guarantees !HasInternalOverlap(), so every logical index maps to a unique
  // physical element and parallel writes are race-free).
  CHECK(!tensor->HasInternalOverlap())
      << "CPU Fill: cannot write into tensor with internal memory overlap.";
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  common::CollapseStridedDims(tensor->Dims(), tensor->Strides(), eff_dims,
                              eff_strides);
  const auto linear_strides = common::ComputeLinearStrides(eff_dims);
  const size_t ndim = eff_dims.size();

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=, &eff_strides, &linear_strides]<typename T>() {
        auto *data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
#pragma omp parallel for
        for (int64_t idx = 0; idx < static_cast<int64_t>(num_elements); ++idx) {
          int64_t rem = idx;
          int64_t dst_offset = 0;
          for (size_t d = 0; d < ndim; ++d) {
            const int64_t coord = rem / linear_strides[d];
            rem %= linear_strides[d];
            dst_offset += coord * eff_strides[d];
          }
          data[dst_offset] = casted_value;
        }
      },
      "CPU Strided Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
