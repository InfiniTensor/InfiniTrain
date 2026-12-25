#include "infini_train/include/autograd/dropout.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DropoutForward(
    const std::shared_ptr<Tensor> &input, float p) {
  CHECK_GE(p, 0.0f);
  CHECK_LE(p, 1.0f);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  auto mask = std::make_shared<Tensor>(input->Dims(), DataType::kUINT8,
                                       input->GetDevice());
  const size_t num_elements = input->NumElements();

  if (p == 0.0f) {
    output->CopyFrom(*input);
    mask->Fill(uint8_t{1});
    return {output, mask};
  }
  if (p >= 1.0f) {
    output->Fill(0.0f);
    mask->Fill(uint8_t{0});
    return {output, mask};
  }

  const float scale = 1.0f / (1.0f - p);
  const uint64_t seed = infini_train::autograd::NextDropoutSeed();

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        uint8_t *mask_ptr = static_cast<uint8_t *>(mask->DataPtr());
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        for (size_t idx = 0; idx < num_elements; ++idx) {
          const bool keep = dist(rng) >= p;
          mask_ptr[idx] = keep ? 1 : 0;
          out_ptr[idx] =
              keep ? common::cpu::Cast<T>(
                         common::cpu::Cast<float>(in_ptr[idx]) * scale)
                   : common::cpu::Cast<T>(0.0f);
        }
      },
      "CPU DropoutForward");
  return {output, mask};
}

std::shared_ptr<Tensor> DropoutBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &mask, float p) {
  CHECK_EQ(grad_output->NumElements(), mask->NumElements());
  CHECK_EQ(static_cast<int>(mask->Dtype()), static_cast<int>(DataType::kUINT8));
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  if (p >= 1.0f) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  const float scale = (p == 0.0f) ? 1.0f : (1.0f / (1.0f - p));
  const size_t num_elements = grad_output->NumElements();

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *grad_out_ptr = static_cast<const T *>(grad_output->DataPtr());
        const uint8_t *mask_ptr = static_cast<const uint8_t *>(mask->DataPtr());
        T *grad_in_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for
        for (size_t idx = 0; idx < num_elements; ++idx) {
          grad_in_ptr[idx] =
              mask_ptr[idx] != 0
                  ? common::cpu::Cast<T>(
                        common::cpu::Cast<float>(grad_out_ptr[idx]) * scale)
                  : common::cpu::Cast<T>(0.0f);
        }
      },
      "CPU DropoutBackward");
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_DROPOUT_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_DROPOUT_KERNEL(DropoutForward)
REGISTER_CPU_DROPOUT_KERNEL(DropoutBackward)

#undef REGISTER_CPU_DROPOUT_KERNEL
