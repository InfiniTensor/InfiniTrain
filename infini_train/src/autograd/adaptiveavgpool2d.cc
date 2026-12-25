#include "infini_train/include/autograd/adaptiveavgpool2d.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace adaptive_avg_pool2d {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                int64_t output_size) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "AdaptiveAvgPool2dForward"}, input,
      output_size);
}

std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::vector<int64_t> &input_dims,
                                 int64_t output_size) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "AdaptiveAvgPool2dBackward"},
      grad_output, input_dims, output_size);
}
}  // namespace adaptive_avg_pool2d

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {adaptive_avg_pool2d::Forward(input, output_size_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // Backward only needs input_dims (no saved tensors required).
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in AdaptiveAvgPool2d::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];

  std::shared_ptr<Tensor> grad_input = nullptr;
  if (need_grad_input) {
    grad_input =
        adaptive_avg_pool2d::Backward(grad_output, input_dims_, output_size_);
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
