#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  const bool is_strided = input && !input->IsContiguous();
  if (is_strided && utils::StridedForceFallback()) {
    input = strided::EnsureContiguousWithFeedback(input, "CpuCast",
                                                  "force_contiguous_fallback");
  } else if (is_strided) {
    utils::StridedFeedback::Instance().RecordHit("CpuCast", input->Dims(),
                                                 input->Strides());
  }
  auto device = input->GetDevice();
  auto dst_tensor = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const bool run_strided = input && !input->IsContiguous();
  const auto dims = input->Dims();
  const auto strides = input->Strides();

  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());
        const size_t numel = dst_tensor->NumElements();
        if (!run_strided) {
#pragma omp parallel for simd
          for (size_t i = 0; i < numel; ++i) {
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          }
        } else {
#pragma omp parallel for
          for (size_t i = 0; i < numel; ++i) {
            const int64_t off = strided::ComputeStridedElementOffset(
                static_cast<int64_t>(i), dims, strides);
            dst[i] = common::cpu::Cast<Tdst>(src[off]);
          }
        }
      },
      "CPU Cast");

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CAST_KERNEL(Cast)

#undef REGISTER_CPU_CAST_KERNEL
