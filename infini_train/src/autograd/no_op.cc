#include "infini_train/include/autograd/no_op.h"

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return {Tensor::ReshapeLayout(input_tensors[0], output_dims_, allow_copy_,
                                /*backward=*/false)};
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
  // Undo the logical reshape using the seed's own layout. Even a zero-copy
  // forward may receive a gradient that cannot be viewed in the input shape.
  return {Tensor::ReshapeLayout(grad_outputs[0], input_dims_,
                                /*allow_copy=*/true, /*backward=*/true)};
}
}  // namespace infini_train::autograd
