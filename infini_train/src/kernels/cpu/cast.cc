#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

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

  const bool is_contiguous = input->IsContiguous();
  const common::StrideMeta meta =
      is_contiguous ? common::StrideMeta{}
                    : utils::BuildStrideMeta(input->Dims(), input->Strides());

  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());
        if (is_contiguous) {
#pragma omp parallel for simd
          for (size_t i = 0; i < num_elements; ++i) {
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          }
        } else {
#pragma omp parallel for schedule(static) if (num_elements > 4096)
          for (int64_t i = 0; i < static_cast<int64_t>(num_elements); ++i) {
            int64_t rem = i;
            int64_t src_off = 0;
            for (int d = 0; d < meta.ndim; ++d) {
              const int64_t coord = rem / meta.out_strides[d];
              rem %= meta.out_strides[d];
              src_off += coord * meta.strides[d];
            }
            dst[i] = common::cpu::Cast<Tdst>(src[src_off]);
          }
        }
      },
      "CPU Cast");

  return dst_tensor;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CAST_KERNEL(Cast)
REGISTER_STRIDE_CAPABILITY(infini_train::Device::DeviceType::kCPU, Cast,
                           infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CPU_CAST_KERNEL
