#include "infini_train/include/autograd/no_op.h"

#include "glog/logging.h"

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto dims = layout::InferShape(output_dims_, input->NumElements());
  if (mode_ == Mode::kContiguous && !input->IsContiguous()) {
    layout::Report("Contiguous", *input, "copy: materialize logical order");
    return {input->DenseCopy()};
  }
  return {layout::Reshape(*input, dims, mode_ != Mode::kView)};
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

  return {layout::Reshape(*grad_output, input_dims_, true)};
}

}  // namespace infini_train::autograd
