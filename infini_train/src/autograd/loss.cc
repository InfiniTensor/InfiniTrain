#include "infini_train/include/autograd/loss.h"

#include "glog/logging.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyForward"}, input, target)};
}

void CrossEntropy::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];
  ctx_.SaveForBackward({input, target});
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &target = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyBackward"}, input, target, grad_output);
  return {grad_input, nullptr};
}

BFloat16ProjectionLoss::BFloat16ProjectionLoss()
    : Function("BFloat16ProjectionLossFunction") {}

std::vector<std::shared_ptr<Tensor>> BFloat16ProjectionLoss::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {inputs.at(0)->GetDevice().type(), "BFloat16ProjectionLossForward"},
      inputs.at(0), inputs.at(1));
}

void BFloat16ProjectionLoss::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  ctx_.MarkNonDifferentiable({outputs.at(1)});
  ctx_.SaveForBackward({inputs.at(0), inputs.at(1), outputs.at(1)});
}

std::vector<std::shared_ptr<Tensor>> BFloat16ProjectionLoss::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  const auto projection = std::dynamic_pointer_cast<Linear>(InputFunction(0));
  const bool reuse = IsExecutingBackward() && projection &&
                     projection->CanUseBf16GradOutput() &&
                     !HasBackwardHooks() && ctx_.OwnsSavedTensor(0);
  auto saved = ctx_.GetSavedTensors();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
              {saved[0]->GetDevice().type(),
               "BFloat16ProjectionLossBackwardWithReuse"},
              saved[0], saved[1], saved[2], grads.at(0), reuse),
          nullptr};
}
}  // namespace infini_train::autograd
