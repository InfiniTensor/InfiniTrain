#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto device = input->GetDevice();
  auto dst_tensor = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const bool is_contiguous = input->IsContiguous();

  if (is_contiguous) {
    core::cpu::DispatchCpuFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
          auto src = static_cast<const Tsrc *>(input->DataPtr());
#pragma omp parallel for simd
          for (size_t i = 0; i < dst_tensor->NumElements(); ++i) {
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          }
        },
        "CPU Cast");
    return dst_tensor;
  }

  const auto coalesced = CoalesceDimensions(input->Dims(), {input->Strides()});
  const auto &dims = coalesced.dims;
  const auto &src_strides = coalesced.strides_list[0];
  const auto out_strides = ComputeContiguousStrides(dims);
  const size_t ndim = dims.size();
  const size_t num_elements = dst_tensor->NumElements();

  core::cpu::DispatchCpuFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [&]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());
#pragma omp parallel for
        for (size_t i = 0; i < num_elements; ++i) {
          int64_t rem = static_cast<int64_t>(i);
          int64_t src_off = 0;
          for (size_t d = 0; d < ndim; ++d) {
            const int64_t coord = rem / out_strides[d];
            rem %= out_strides[d];
            src_off += coord * src_strides[d];
          }
          dst[i] = common::cpu::Cast<Tdst>(src[src_off]);
        }
      },
      "CPU Cast (strided)");

  return dst_tensor;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CAST_KERNEL(Cast)

#undef REGISTER_CPU_CAST_KERNEL
