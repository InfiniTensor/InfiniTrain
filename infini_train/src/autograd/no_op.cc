#include "infini_train/include/autograd/no_op.h"

#include <optional>

#include "glog/logging.h"

#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {TensorLayout::View(*input, output_dims_)};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  if (!TensorLayout::ViewStrides(*grad_output, input_dims_)) {
    StrideFeedback::Record("ViewBackward", *grad_output, true,
                           "incompatible gradient strides");
    return {TensorLayout::View(*TensorLayout::Materialize(*grad_output),
                               input_dims_)};
  }
  return {TensorLayout::View(*grad_output, input_dims_)};
}

}  // namespace infini_train::autograd
