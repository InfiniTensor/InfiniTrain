#include <stddef.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (tensor->IsContiguous()) {
          std::fill_n(data, tensor->NumElements(), casted_value);
        } else {
          for (size_t index = 0; index < tensor->NumElements(); ++index) {
            data[tensor->LogicalOffset(index)] = casted_value;
          }
        }
      },
      "CPU Fill");
}

REGISTER_KERNEL_WITH_ACCESS(Device::DeviceType::kCPU, Fill, Fill,
                            {core::TensorAccessMode::kWrite},
                            OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cpu
