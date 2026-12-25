#include <algorithm>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  if (!tensor->IsContiguous() && tensor->NumElements() > 0) {
    // 非连续视图必须按 stride 原地写入：先物化一个连续值张量，再写回目标布局，
    // 避免误写 Storage 中不属于该视图的区间，也避免视图写入静默丢失。
    auto contiguous = std::make_shared<Tensor>(tensor->Dims(), tensor->Dtype(),
                                               tensor->GetDevice());
    contiguous->Fill(scalar);
    auto device = tensor->GetDevice();
    core::DeviceGuard guard(device);
    Dispatcher::Instance()
        .GetKernel({device.type(), "StridedCopy"})
        .Call<void>(contiguous, tensor);
    feedback::StrideFeedback::Instance().Record(
        "Fill", feedback::StrideSupport::kNative, "strided in-place fill",
        feedback::DescribeLayout(*tensor));
    return;
  }
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        auto data = reinterpret_cast<T *>(tensor->DataPtr());
        const T casted_value = scalar.to<T>();
        std::fill(data, data + tensor->NumElements(), casted_value);
      },
      "CPU Fill");
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FILL_KERNEL(Fill)

#undef REGISTER_CPU_FILL_KERNEL
