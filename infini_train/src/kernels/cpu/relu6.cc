#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(input->IsContiguous());
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  for (int64_t idx = 0; idx < input->NumElements(); ++idx) {
    const float value = input_ptr[idx];
    output_ptr[idx] = value < 0.0f ? 0.0f : value;
  }

  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == input->Dtype());
  CHECK(grad_output->GetDevice() == input->GetDevice());
  CHECK(grad_output->Dims() == input->Dims());
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t idx = 0; idx < input->NumElements(); ++idx) {
    const float value = input_ptr[idx];
    grad_input_ptr[idx] = value <= 0.0f ? 0.0f : grad_output_ptr[idx];
  }

  return grad_input;
}
std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(input->IsContiguous());
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  for (int64_t idx = 0; idx < input->NumElements(); ++idx) {
    const float value = input_ptr[idx];
    output_ptr[idx] = value < 0.0f ? 0.0f : (value > 6.0f ? 6.0f : value);
  }

  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == input->Dtype());
  CHECK(grad_output->GetDevice() == input->GetDevice());
  CHECK(grad_output->Dims() == input->Dims());
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t idx = 0; idx < input->NumElements(); ++idx) {
    const float value = input_ptr[idx];
    grad_input_ptr[idx] =
        value > 0.0f && value < 6.0f ? grad_output_ptr[idx] : 0.0f;
  }

  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU6_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU6_KERNEL(ReLUForward)
REGISTER_CPU_RELU6_KERNEL(ReLUBackward)
REGISTER_CPU_RELU6_KERNEL(ReLU6Forward)
REGISTER_CPU_RELU6_KERNEL(ReLU6Backward)

#undef REGISTER_CPU_RELU6_KERNEL
