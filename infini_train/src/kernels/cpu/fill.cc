#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const bool overlapping = tensor->HasInternalOverlap();
  std::vector<int64_t> distinct_dims;
  if (overlapping) {
    distinct_dims = tensor->Dims();
    for (size_t d = 0; d < distinct_dims.size(); ++d)
      if (tensor->Strides()[d] == 0) distinct_dims[d] = 1;
  }
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (tensor->IsContiguous()) {
          if (tensor->NumElements())
            std::fill(data, data + tensor->NumElements(), casted_value);
        } else if (overlapping) {
          // Expand aliases many logical elements; a scalar fill writes each
          // distinct storage element once and remains safe for zero strides.
          layout::ForEachOffset(
              distinct_dims, tensor->Strides(),
              [&](size_t, size_t offset) { data[offset] = casted_value; });
        } else {
          layout::ForEachOffset(
              tensor->Dims(), tensor->Strides(),
              [&](size_t, size_t offset) { data[offset] = casted_value; });
        }
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU, Fill,
                                  infini_train::kernels::cpu::Fill, true, false,
                                  infini_train::MutatedArgs<0>())
