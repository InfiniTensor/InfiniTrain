#include "infini_train/include/nn/modules/activations.h"

#include <cmath>
#include <memory>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::Sigmoid>()->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> NewGELU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  const auto &input = x[0];
  if (input->GetDevice().type() == Device::DeviceType::kCUDA &&
      (input->Dtype() == DataType::kFLOAT32 ||
       (input->Dtype() == DataType::kBFLOAT16 &&
        GetCurrentAutocastContext().enabled))) {
    return std::make_shared<autograd::NewGELU>()->Apply(x);
  }
  return {
      0.5 * input *
      (1.0 + function::Tanh(std::sqrt(2.0 / M_PI) *
                            (input + 0.044715 * function::Pow(input, 3.0))))};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return std::make_shared<autograd::SwiGLU>()->Apply(x);
}
}  // namespace infini_train::nn
