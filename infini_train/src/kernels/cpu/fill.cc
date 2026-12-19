#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  CHECK(!HasInternalOverlap(tensor->Dims(), tensor->Strides()))
      << "CPU Fill: cannot fill tensor with internal storage overlap";
  if (tensor->NumElements() > 0 && tensor->GetStorage()) {
    tensor->GetStorage()->BumpVersion();
  }

  if (tensor->IsContiguous()) {
    core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          auto data = reinterpret_cast<T *>(tensor->DataPtr());
          const T casted_value = scalar.to<T>();
          std::fill(data, data + tensor->NumElements(), casted_value);
        },
        "CPU Fill");
    return;
  }

  const auto coalesced =
      CoalesceDimensions(tensor->Dims(), {tensor->Strides()});
  const auto &dims = coalesced.dims;
  const auto &dst_strides = coalesced.strides_list[0];
  const auto out_strides = ComputeContiguousStrides(dims);
  const size_t ndim = dims.size();
  const size_t num_elements = tensor->NumElements();

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
#pragma omp parallel for
        for (size_t i = 0; i < num_elements; ++i) {
          int64_t rem = static_cast<int64_t>(i);
          int64_t dst_off = 0;
          for (size_t d = 0; d < ndim; ++d) {
            const int64_t coord = rem / out_strides[d];
            rem %= out_strides[d];
            dst_off += coord * dst_strides[d];
          }
          data[dst_off] = casted_value;
        }
      },
      "CPU Fill (strided)");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
