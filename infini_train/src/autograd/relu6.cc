#include "infini_train/include/autograd/relu6.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace relu6 {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "Relu6Forward"}, input);
}

std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "Relu6Backward"}, grad_output, input);
}
}  // namespace relu6

std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {relu6::Forward(input)};
}

void ReLU6::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  // Backward needs input to determine the gradient mask (0 < x < 6).
  ctx_.SaveForBackward({need_input ? input_tensors[0] : nullptr});
}

std::vector<std::shared_ptr<Tensor>> ReLU6::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in ReLU6::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];

  std::shared_ptr<Tensor> grad_input = nullptr;
  if (need_grad_input) {
    grad_input = relu6::Backward(grad_output, input);
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
