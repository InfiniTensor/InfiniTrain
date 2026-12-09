#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const bool is_contiguous = tensor->IsContiguous();
  if (!is_contiguous && strided::HasBroadcastZeroStride(*tensor)) {
    throw std::runtime_error(
        "CPU Fill: cannot safely fill a broadcast tensor with zero stride");
  }
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t numel = tensor->NumElements();
  if (!is_contiguous) {
    utils::StridedFeedback::Instance().RecordHit("CpuFill", dims, strides);
  }
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        if (is_contiguous) {
          std::fill(data, data + numel, casted_value);
        } else {
          for (size_t i = 0; i < numel; ++i) {
            const int64_t off = strided::ComputeStridedElementOffset(
                static_cast<int64_t>(i), dims, strides);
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

#undef REGISTER_CPU_FILL_KERNEL
