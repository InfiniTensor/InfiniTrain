#include "infini_train/include/autograd/no_op.h"

#include <optional>
#include <stdexcept>

#include "glog/logging.h"

#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto sizes = layout::InferSizes(output_dims_, input->NumElements());
  if (materialize_) {
    auto dense = layout::Materialize(*input);
    return {sizes == dense->Dims()
                ? dense
                : std::make_shared<Tensor>(*dense, 0, sizes)};
  }
  auto strides = layout::ViewStrides(*input, sizes);
  if (!strides) {
    throw std::invalid_argument(
        "View cannot merge incompatible strides. Use Reshape or Contiguous");
  }
  auto output = std::make_shared<Tensor>(*input, sizes, *strides, 0);
  layout::Report("View", *output, layout::Path::kView,
                 "compatible stride runs");
  return {output};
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

  return {grad_output->Reshape(input_dims_)};
}

}  // namespace infini_train::autograd
