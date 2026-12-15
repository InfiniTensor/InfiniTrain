#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  utils::AssertNoInternalOverlap(*tensor);
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }
  if (tensor->Storage()) {
    tensor->Storage()->BumpVersion();
  }

  const bool is_contiguous = tensor->IsContiguous();
  const common::StrideMeta meta =
      is_contiguous ? common::StrideMeta{}
                    : utils::BuildStrideMeta(tensor->Dims(), tensor->Strides());

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (is_contiguous) {
          std::fill(data, data + num_elements, casted_value);
        } else {
          for (int64_t i = 0; i < static_cast<int64_t>(num_elements); ++i) {
            int64_t rem = i;
            int64_t off = 0;
            for (int d = 0; d < meta.ndim; ++d) {
              const int64_t coord = rem / meta.out_strides[d];
              rem %= meta.out_strides[d];
              off += coord * meta.strides[d];
            }
            data[off] = casted_value;
          }
        }
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)
REGISTER_STRIDE_CAPABILITY(infini_train::Device::DeviceType::kCPU, Fill,
                           infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CPU_FILL_KERNEL
