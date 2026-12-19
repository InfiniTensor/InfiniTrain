// CPU kernel for ReLU: element-wise max(0, x).
//
// Layout: NCHW (or any shape), FP32.
// input:  arbitrary shape
// output: same shape as input
//
// Forward:  out = max(0, x)
// Backward: grad_x = grad_out * (x > 0 ? 1 : 0)

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  const auto &dims = input->Dims();
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  const float *in_data = static_cast<const float *>(input->DataPtr());
  float *out_data = static_cast<float *>(output->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    out_data[i] = in_data[i] > 0.0f ? in_data[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> ReluBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  const auto &dims = input->Dims();
  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    gi_data[i] = in_data[i] > 0.0f ? go_data[i] : 0.0f;
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU_KERNEL(kernel_name)                           \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU_KERNEL(ReluForward)
REGISTER_CPU_RELU_KERNEL(ReluBackward)

#undef REGISTER_CPU_RELU_KERNEL
