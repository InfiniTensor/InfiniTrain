#include <stdint.h>

#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void StridedCopyInto(const std::shared_ptr<Tensor> &input,
                     const std::shared_ptr<Tensor> &output) {
  CHECK(input->Dims() == output->Dims() && input->Dtype() == output->Dtype() &&
        input->GetDevice() == output->GetDevice());
  if (!input->NumElements()) return;
  const auto source = stride::PrepareCopySource(input, output);
  StrideFeedback::Instance().RecordCopy(*input);
  const auto &dims = input->Dims();
  const auto &strides = source->Strides();
  const auto &destination = output->Strides();
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *src = static_cast<const T *>(source->DataPtr());
        auto *dst = static_cast<T *>(output->DataPtr());
        for (size_t index = 0; index < output->NumElements(); ++index) {
          size_t remaining = index;
          size_t offset = 0;
          size_t target = 0;
          for (size_t dim = dims.size(); dim-- > 0;) {
            offset += remaining % dims[dim] * strides[dim];
            target += remaining % dims[dim] * destination[dim];
            remaining /= dims[dim];
          }
          dst[target] = src[offset];
        }
      },
      "CPU StridedCopy");
}

std::shared_ptr<Tensor> StridedCopy(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  StridedCopyInto(input, output);
  return output;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopy,
                infini_train::kernels::cpu::StridedCopy)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCPU, StridedCopy)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopyInto,
                infini_train::kernels::cpu::StridedCopyInto)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCPU, StridedCopyInto)
