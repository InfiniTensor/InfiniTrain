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
#include "infini_train/src/layout_dispatch.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::cpu {

void CastOut(const Tensor &input, Tensor &output) {
  LayoutRead read(input);
  auto write = output.BeginWrite();
  const size_t count = input.NumElements();
  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {output.Dtype(), input.Dtype()},
      [&]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(write.MutableDataPtr());
        auto src = static_cast<const Tsrc *>(read.Data());
        if (input.IsContiguous() && output.IsContiguous()) {
#pragma omp parallel for simd
          for (size_t i = 0; i < count; ++i)
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          return;
        }
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i) {
          const auto from =
              input.IsContiguous()
                  ? i
                  : LayoutOffset(i, input.Dims(), input.Strides());
          const auto to =
              output.IsContiguous()
                  ? i
                  : LayoutOffset(i, output.Dims(), output.Strides());
          dst[to] = common::cpu::Cast<Tdst>(src[from]);
        }
      },
      "CPU Cast");
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  CastOut(*input, *dst);
  return dst;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Cast,
                infini_train::kernels::cpu::Cast)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, CastOut,
                infini_train::kernels::cpu::CastOut)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, CastStrided,
                infini_train::kernels::cpu::CastOut)
