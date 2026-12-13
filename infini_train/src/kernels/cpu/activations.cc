#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>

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
  const size_t num_elements = input->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const float val = common::cpu::Cast<float>(in_ptr[idx]);
          if (std::isnan(val)) {
            out_ptr[idx] = in_ptr[idx];
          } else {
            out_ptr[idx] = common::cpu::Cast<T>(val > 0.0f ? val : 0.0f);
          }
        }
      },
      "CPU ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  auto output_casted =
      output->Dtype() == grad_output->Dtype()
          ? output
          : std::make_shared<Tensor>(output->To(grad_output->Dtype()));
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *out_ptr = static_cast<const T *>(output_casted->DataPtr());
        const T *grad_out_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *grad_in_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const float y = common::cpu::Cast<float>(out_ptr[idx]);
          if (std::isnan(y)) {
            grad_in_ptr[idx] = grad_out_ptr[idx];
          } else {
            grad_in_ptr[idx] =
                y > 0.0f ? grad_out_ptr[idx] : common::cpu::Cast<T>(0.0f);
          }
        }
      },
      "CPU ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t num_elements = input->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const float val = common::cpu::Cast<float>(in_ptr[idx]);
          if (std::isnan(val)) {
            out_ptr[idx] = in_ptr[idx];
          } else {
            const float clamped = val < 0.0f ? 0.0f : (val > 6.0f ? 6.0f : val);
            out_ptr[idx] = common::cpu::Cast<T>(clamped);
          }
        }
      },
      "CPU ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  auto output_casted =
      output->Dtype() == grad_output->Dtype()
          ? output
          : std::make_shared<Tensor>(output->To(grad_output->Dtype()));
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *out_ptr = static_cast<const T *>(output_casted->DataPtr());
        const T *grad_out_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *grad_in_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const float y = common::cpu::Cast<float>(out_ptr[idx]);
          if (std::isnan(y)) {
            grad_in_ptr[idx] = grad_out_ptr[idx];
          } else {
            grad_in_ptr[idx] = (y > 0.0f && y < 6.0f)
                                   ? grad_out_ptr[idx]
                                   : common::cpu::Cast<T>(0.0f);
          }
        }
      },
      "CPU ReLU6Backward");
  return grad_input;
}

std::shared_ptr<Tensor> AddReLUForward(const std::shared_ptr<Tensor> &a,
                                       const std::shared_ptr<Tensor> &b) {
  CHECK_EQ(a->NumElements(), b->NumElements());
  CHECK(a->Dtype() == b->Dtype());
  auto output = std::make_shared<Tensor>(a->Dims(), a->Dtype(), a->GetDevice());
  const size_t num_elements = a->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      a->Dtype(),
      [=]<typename T>() {
        const T *a_ptr = static_cast<const T *>(a->DataPtr());
        const T *b_ptr = static_cast<const T *>(b->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const float s = common::cpu::Cast<float>(a_ptr[idx]) +
                          common::cpu::Cast<float>(b_ptr[idx]);
          out_ptr[idx] = std::isnan(s)
                             ? common::cpu::Cast<T>(s)
                             : common::cpu::Cast<T>(s > 0.0f ? s : 0.0f);
        }
      },
      "CPU AddReLUForward");
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  auto ga = ReLUBackward(output, grad_output);
  auto gb = std::make_shared<Tensor>(ga->Dims(), ga->Dtype(), ga->GetDevice());
  gb->CopyFrom(*ga);
  return {ga, gb};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACTIVATION_KERNEL(ReLUForward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLUBackward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLU6Forward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLU6Backward)
REGISTER_CPU_ACTIVATION_KERNEL(AddReLUForward)
REGISTER_CPU_ACTIVATION_KERNEL(AddReLUBackward)

#undef REGISTER_CPU_ACTIVATION_KERNEL
