#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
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

  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());
        if (!input->IsContiguous()) {
          for (size_t index = 0; index < dst_tensor->NumElements(); ++index) {
            dst[index] =
                common::cpu::Cast<Tdst>(src[input->LogicalOffset(index)]);
          }
          return;
        }
#pragma omp parallel for simd
        for (size_t i = 0; i < dst_tensor->NumElements(); ++i) {
          dst[i] = common::cpu::Cast<Tdst>(src[i]);
        }
      },
      "CPU Cast");

  return {dst_tensor};
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCPU, Cast, Cast,
                            OperandLayout::kStrided)

}  // namespace infini_train::kernels::cpu
