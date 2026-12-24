#include <algorithm>
#include <memory>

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
        for (int64_t linear = 0; linear < tensor->NumElements(); ++linear) {
          int64_t remaining = linear;
          int64_t offset = 0;
          for (int64_t dim = static_cast<int64_t>(tensor->Dims().size()) - 1;
               dim >= 0; --dim) {
            const int64_t coordinate = remaining % tensor->Dims()[dim];
            remaining /= tensor->Dims()[dim];
            offset += coordinate * tensor->Strides()[dim];
          }
          data[offset] = casted_value;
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
