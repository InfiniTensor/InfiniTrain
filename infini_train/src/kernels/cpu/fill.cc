#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const auto dims = tensor->Dims();
  const auto strides = tensor->Strides();
  const bool dense = tensor->IsContiguous();
  const int64_t num_elements = static_cast<int64_t>(tensor->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (dense) {
          std::fill(data, data + num_elements, casted_value);
          return;
        }

        // Strided view: walk the logical element order so that only the
        // elements covered by the view are written, and shared storage
        // outside of the view stays untouched.
        std::vector<int64_t> coord(dims.size(), 0);
        for (int64_t idx = 0; idx < num_elements; ++idx) {
          int64_t offset = 0;
          for (size_t dim = 0; dim < dims.size(); ++dim) {
            offset += coord[dim] * strides[dim];
          }
          data[offset] = casted_value;

          for (int64_t dim = static_cast<int64_t>(dims.size()) - 1; dim >= 0;
               --dim) {
            if (++coord[dim] < dims[dim]) {
              break;
            }
            coord[dim] = 0;
          }
        }
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::Fill)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
