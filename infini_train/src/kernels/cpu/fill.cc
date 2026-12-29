#include <stddef.h>

#include <algorithm>
#include <memory>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cpu {
void FillStrided(Tensor &tensor, Scalar scalar) {
  auto write = tensor.BeginWrite();
  const auto count = tensor.NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor.Dtype(),
      [&]<typename T>() {
        const T value = scalar.to<T>();
        auto data = static_cast<T *>(write.MutableDataPtr());
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
          data[LayoutOffset(i, write.dims, write.strides)] = value;
      },
      "CPU FillStrided");
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        WriteTarget(*tensor, [&](void *ptr) {
          auto data = static_cast<T *>(ptr);
          const T casted_value = scalar.to<T>();
          std::fill(data, data + tensor->NumElements(), casted_value);
        });
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)
REGISTER_CPU_FILL_KERNEL(FillStrided)

#undef REGISTER_CPU_FILL_KERNEL
