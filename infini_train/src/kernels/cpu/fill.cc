#include <stddef.h>
#include <stdint.h>

#include <algorithm>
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
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (tensor->IsContiguous()) {
          std::fill(data, data + tensor->NumElements(), casted_value);
          return;
        }

        const auto &dims = tensor->Dims();
        const auto &strides = tensor->Strides();
        std::vector<int64_t> output_strides(dims.size(), 1);
        for (size_t i = dims.size(); i > 1; --i) {
          output_strides[i - 2] = output_strides[i - 1] * dims[i - 1];
        }
        for (size_t output_index = 0; output_index < tensor->NumElements();
             ++output_index) {
          size_t remaining = output_index;
          size_t input_index = 0;
          for (size_t dim = 0; dim < dims.size(); ++dim) {
            const auto index =
                remaining / static_cast<size_t>(output_strides[dim]);
            remaining %= static_cast<size_t>(output_strides[dim]);
            input_index += index * static_cast<size_t>(strides[dim]);
          }
          data[input_index] = casted_value;
        }
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
