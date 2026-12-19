// CPU kernel for ReLU6: element-wise min(max(x, 0), 6).
//
// Layout: NCHW (or any shape), FP32.
// input:  arbitrary shape
// output: same shape as input
//
// Forward:  out = min(max(x, 0), 6)
// Backward: grad_x = grad_out * (0 < x < 6 ? 1 : 0)

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {
constexpr float kRelu6Threshold = 6.0f;
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  const auto &dims = input->Dims();
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  const float *in_data = static_cast<const float *>(input->DataPtr());
  float *out_data = static_cast<float *>(output->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    float val = in_data[i];
    if (val < 0.0f) {
      val = 0.0f;
    } else if (val > kRelu6Threshold) {
      val = kRelu6Threshold;
    }
    out_data[i] = val;
  }
  return output;
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  const auto &dims = input->Dims();
  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    float x = in_data[i];
    gi_data[i] = (x > 0.0f && x < kRelu6Threshold) ? go_data[i] : 0.0f;
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU6_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU6_KERNEL(Relu6Forward)
REGISTER_CPU_RELU6_KERNEL(Relu6Backward)

#undef REGISTER_CPU_RELU6_KERNEL
