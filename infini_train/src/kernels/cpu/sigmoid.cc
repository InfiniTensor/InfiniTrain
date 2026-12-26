#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  const auto sigmoid = [](float value) { return 1.0f / (1.0f + exp(-value)); };
  if (input->IsContiguous()) {
    const auto n = input->NumElements();
    for (size_t i = 0; i < n; ++i) output_ptr[i] = sigmoid(input_ptr[i]);
  } else {
    layout::ForEachOffset(input->Dims(), input->Strides(),
                          [&](size_t i, size_t offset) {
                            output_ptr[i] = sigmoid(input_ptr[offset]);
                          });
  }
  return output;
}

std::shared_ptr<Tensor> SigmoidBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32);
  const float *output_ptr = static_cast<const float *>(output->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  CHECK(output->Dims() == grad_output->Dims());
  const auto backward = [](float y, float grad) {
    return grad * y * (1.0f - y);
  };
  if (output->IsContiguous() && grad_output->IsContiguous()) {
    const auto n = output->NumElements();
    for (size_t i = 0; i < n; ++i)
      grad_input_ptr[i] = backward(output_ptr[i], grad_output_ptr[i]);
  } else {
    const auto ys = output->Strides().back();
    const auto gs = grad_output->Strides().back();
    layout::ForEachRow(output->Dims(), [&](size_t row, size_t width) {
      const auto y = output->ElementOffset(row);
      const auto g = grad_output->ElementOffset(row);
      for (size_t col = 0; col < width; ++col)
        grad_input_ptr[row + col] =
            backward(output_ptr[y + col * ys], grad_output_ptr[g + col * gs]);
    });
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SIGMOID_KERNEL(kernel_name)           \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)

REGISTER_CPU_SIGMOID_KERNEL(SigmoidForward)
REGISTER_CPU_SIGMOID_KERNEL(SigmoidBackward)

#undef REGISTER_CPU_SIGMOID_KERNEL
