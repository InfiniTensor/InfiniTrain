#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        const size_t num_elements = tensor->NumElements();
        if (tensor->IsContiguous()) {
          std::fill(data, data + num_elements, casted_value);
        } else {
          const auto &dims = tensor->Dims();
          const auto &strides = tensor->Strides();
          const auto contig_strides =
              TensorImpl::ComputeContiguousStrides(dims);
#pragma omp parallel for
          for (size_t i = 0; i < num_elements; ++i) {
            const auto off = common::cpu::LinearToStridedOffset(
                static_cast<int64_t>(i), dims.size(), dims.data(),
                contig_strides.data(), strides.data());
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
