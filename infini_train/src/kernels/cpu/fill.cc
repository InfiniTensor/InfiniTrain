#include <stddef.h>

#include <algorithm>
#include <memory>
#include <stdexcept>

#include "infini_train/include/common/tensor_index.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  if (tensor->NumElements() == 0) return;
  if (!tensor->Layout().IsNonOverlapping())
    throw std::invalid_argument(
        "Fill cannot write an overlapping tensor layout");
  tensor->BumpVersion();
  const auto index = common::MakeTensorIndex(*tensor);
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (tensor->IsContiguous()) {
          std::fill(data, data + tensor->NumElements(), casted_value);
        } else {
          for (size_t i = 0; i < tensor->NumElements(); ++i)
            data[common::TensorIndexOffset(index, i)] = casted_value;
        }
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                                  \
  REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                          infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
