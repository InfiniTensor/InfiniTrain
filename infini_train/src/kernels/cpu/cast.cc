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
namespace {
// Visits the logical elements of a strided view in row-major order, tracking
// the matching storage offset.
class StridedIndexer {
 public:
  StridedIndexer(const std::vector<int64_t> &dims,
                 const std::vector<int64_t> &strides)
      : dims_(dims), strides_(strides), coord_(dims.size(), 0) {}

  int64_t offset() const { return offset_; }

  void Next() {
    for (int64_t dim = static_cast<int64_t>(dims_.size()) - 1; dim >= 0;
         --dim) {
      if (++coord_[dim] < dims_[dim]) {
        offset_ += strides_[dim];
        return;
      }
      coord_[dim] = 0;
      offset_ -= (dims_[dim] - 1) * strides_[dim];
    }
  }

 private:
  std::vector<int64_t> dims_;
  std::vector<int64_t> strides_;
  std::vector<int64_t> coord_;
  int64_t offset_ = 0;
};
}  // namespace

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
        const size_t num_elements = dst_tensor->NumElements();
        if (input->IsContiguous()) {
#pragma omp parallel for simd
          for (size_t i = 0; i < num_elements; ++i) {
            dst[i] = common::cpu::Cast<Tdst>(src[i]);
          }
          return;
        }
        // Strided input: read each logical element through the layout metadata.
        StridedIndexer cursor(input->Dims(), input->Strides());
        for (size_t i = 0; i < num_elements; ++i) {
          dst[i] = common::cpu::Cast<Tdst>(src[cursor.offset()]);
          cursor.Next();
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
