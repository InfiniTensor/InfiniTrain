#include <algorithm>
#include <cstdint>
#include <memory>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLUForward currently supports FP32";
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t idx = 0; idx < numel; ++idx) {
    output_ptr[idx] = std::max(0.0f, input_ptr[idx]);
  }
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(output->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLUBackward currently supports FP32";
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLUBackward grad_output must be FP32";
  auto grad_input =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32);
  const float *output_ptr = static_cast<const float *>(output->DataPtr());
  const float *grad_out_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_in_ptr = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(output->NumElements());

#pragma omp parallel for
  for (int64_t idx = 0; idx < numel; ++idx) {
    grad_in_ptr[idx] = output_ptr[idx] > 0.0f ? grad_out_ptr[idx] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLU6Forward currently supports FP32";
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t idx = 0; idx < numel; ++idx) {
    output_ptr[idx] = std::min(std::max(0.0f, input_ptr[idx]), 6.0f);
  }
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLU6Backward currently supports FP32";
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU ReLU6Backward grad_output must be FP32";
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_out_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_in_ptr = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t idx = 0; idx < numel; ++idx) {
    const float x = input_ptr[idx];
    grad_in_ptr[idx] = (x > 0.0f && x < 6.0f) ? grad_out_ptr[idx] : 0.0f;
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACTIVATIONS_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACTIVATIONS_KERNEL(ReLUForward)
REGISTER_CPU_ACTIVATIONS_KERNEL(ReLUBackward)
REGISTER_CPU_ACTIVATIONS_KERNEL(ReLU6Forward)
REGISTER_CPU_ACTIVATIONS_KERNEL(ReLU6Backward)

#undef REGISTER_CPU_ACTIVATIONS_KERNEL
