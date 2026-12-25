#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float v = common::cpu::Cast<float>(in_ptr[idx]);
          out_ptr[idx] = common::cpu::Cast<T>(v > 0.0f ? v : 0.0f);
        }
      },
      "CPU ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const int64_t numel = static_cast<int64_t>(grad_output->NumElements());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {grad_output->Dtype(), output->Dtype()},
      [=]<typename TGrad, typename TOut>() {
        const TOut *out_ptr = static_cast<const TOut *>(output->DataPtr());
        const TGrad *go_ptr =
            static_cast<const TGrad *>(grad_output->DataPtr());
        TGrad *gi_ptr = static_cast<TGrad *>(grad_input->DataPtr());
#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float y = common::cpu::Cast<float>(out_ptr[idx]);
          const float dy = common::cpu::Cast<float>(go_ptr[idx]);
          gi_ptr[idx] = common::cpu::Cast<TGrad>(y > 0.0f ? dy : 0.0f);
        }
      },
      "CPU ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float v = common::cpu::Cast<float>(in_ptr[idx]);
          const float clamped = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
          out_ptr[idx] = common::cpu::Cast<T>(clamped);
        }
      },
      "CPU ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(input->NumElements(), grad_output->NumElements());
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const int64_t numel = static_cast<int64_t>(grad_output->NumElements());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {grad_output->Dtype(), input->Dtype()},
      [=]<typename TGrad, typename TIn>() {
        const TIn *in_ptr = static_cast<const TIn *>(input->DataPtr());
        const TGrad *go_ptr =
            static_cast<const TGrad *>(grad_output->DataPtr());
        TGrad *gi_ptr = static_cast<TGrad *>(grad_input->DataPtr());
#pragma omp parallel for simd
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float x = common::cpu::Cast<float>(in_ptr[idx]);
          const float dy = common::cpu::Cast<float>(go_ptr[idx]);
          gi_ptr[idx] =
              common::cpu::Cast<TGrad>((x > 0.0f && x < 6.0f) ? dy : 0.0f);
        }
      },
      "CPU ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU_KERNEL(ReLUForward)
REGISTER_CPU_RELU_KERNEL(ReLUBackward)
REGISTER_CPU_RELU_KERNEL(ReLU6Forward)
REGISTER_CPU_RELU_KERNEL(ReLU6Backward)

#undef REGISTER_CPU_RELU_KERNEL
