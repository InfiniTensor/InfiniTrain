#include "infini_train/include/nn/modules/activations.h"

#include <cmath>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {

const std::shared_ptr<Tensor> &ActivationInput(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CHECK(input != nullptr);
  CHECK(input->Dtype() == DataType::kFLOAT32);
  return input;
}

std::shared_ptr<Tensor> ClampBelowZero(const std::shared_ptr<Tensor> &input) {
  return input->MaskedFill(input->Detach()->Le(0.0f), 0.0f);
}

}  // namespace

ReLU::ReLU() : CloneableModule("ReLU") {}

std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = ActivationInput(inputs);
  if (input->NumElements() == 0) {
    return {input};
  }
  return {ClampBelowZero(input)};
}

ReLU6::ReLU6() : CloneableModule("ReLU6") {}

std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = ActivationInput(inputs);
  if (input->NumElements() == 0) {
    return {input};
  }
  // Include the endpoints in the masks to make their gradients zero.
  return {ClampBelowZero(input)->MaskedFill(input->Detach()->Ge(6.0f), 6.0f)};
}

std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::Sigmoid>()->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> NewGELU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  auto &input = x[0];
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
