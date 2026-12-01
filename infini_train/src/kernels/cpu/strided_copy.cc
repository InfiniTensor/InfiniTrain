#include <cstddef>
#include <memory>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> StridedCopy(const std::shared_ptr<Tensor> &input) {
  StrideFeedback::Instance().RecordCopy();
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(), [&]<typename T>() {
        const auto *src = static_cast<const T *>(input->DataPtr());
        auto *dst = static_cast<T *>(output->DataPtr());
        for (size_t index = 0; index < output->NumElements(); ++index) {
          size_t remaining = index;
          size_t offset = 0;
          for (size_t dim = dims.size(); dim-- > 0;) {
            offset += remaining % dims[dim] * strides[dim];
            remaining /= dims[dim];
          }
          dst[index] = src[offset];
        }
      }, "CPU StridedCopy");
  return output;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopy,
                infini_train::kernels::cpu::StridedCopy)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCPU, StridedCopy)
