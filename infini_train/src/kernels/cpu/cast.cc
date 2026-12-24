#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto device = input->GetDevice();
  auto dst_tensor = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const size_t num_elements = dst_tensor->NumElements();
  if (num_elements == 0) {
    return dst_tensor;
  }

  if (input->IsContiguous()) {
    core::cpu::DispatchCpuFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
          auto src = static_cast<const Tsrc *>(input->DataPtr());
#pragma omp parallel for simd
          for (size_t i = 0; i < num_elements; ++i) {
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          }
        },
        "CPU Cast");
    return dst_tensor;
  }

  // Native strided read path: DataPtr() already includes input's byte offset.
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  common::CollapseStridedDims(input->Dims(), input->Strides(), eff_dims,
                              eff_strides);
  const auto linear_strides = common::ComputeLinearStrides(eff_dims);
  const size_t ndim = eff_dims.size();

  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=, &eff_strides, &linear_strides]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());
#pragma omp parallel for
        for (int64_t dst_idx = 0; dst_idx < static_cast<int64_t>(num_elements);
             ++dst_idx) {
          int64_t rem = dst_idx;
          int64_t src_offset = 0;
          for (size_t d = 0; d < ndim; ++d) {
            const int64_t coord = rem / linear_strides[d];
            rem %= linear_strides[d];
            src_offset += coord * eff_strides[d];
          }
          dst[dst_idx] = common::cpu::Cast<Tdst>(src[src_offset]);
        }
      },
      "CPU Strided Cast");

  return dst_tensor;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CAST_KERNEL(Cast)

#undef REGISTER_CPU_CAST_KERNEL
