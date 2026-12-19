#include "infini_train/include/autograd/flatten.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace flatten {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "FlattenForward"}, input);
}

std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::vector<int64_t> &input_dims) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "FlattenBackward"}, grad_output,
      input_dims);
}
}  // namespace flatten

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {flatten::Forward(input)};
}

void Flatten::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Flatten::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto grad_input = flatten::Backward(grad_output, input_dims_);
  return {grad_input};
}
}  // namespace infini_train::autograd
