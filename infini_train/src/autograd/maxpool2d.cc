#include "infini_train/include/autograd/maxpool2d.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace maxpool2d {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                int64_t kH, int64_t kW, int64_t stride,
                                int64_t padding) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "MaxPool2dForward"}, input, kH, kW, stride,
      padding);
}

std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &grad_output,
                                 int64_t kH, int64_t kW, int64_t stride,
                                 int64_t padding) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "MaxPool2dBackward"}, input,
      grad_output, kH, kW, stride, padding);
}
}  // namespace maxpool2d

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  return {maxpool2d::Forward(input, kH_, kW_, stride_, padding_)};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  // Backward recomputes argmax from the saved input.
  ctx_.SaveForBackward({need_input ? input : nullptr});
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in MaxPool2d::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];

  std::shared_ptr<Tensor> grad_input = nullptr;
  if (need_grad_input) {
    grad_input =
        maxpool2d::Backward(input, grad_output, kH_, kW_, stride_, padding_);
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
