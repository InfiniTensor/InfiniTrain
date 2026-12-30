#include "infini_train/include/autograd/no_op.h"

#include <optional>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {input->ViewStorage(output_dims_)};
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

  if (!grad_output->IsContiguous()) {
    const auto strides = grad_output->ViewStrides(input_dims_);
    if (strides) {
      return {grad_output->AliasView(input_dims_, *strides, 0)};
    }
    utils::StrideFeedback::Instance().Record(
        kType, "backward", grad_output->GetDevice().type(),
        utils::StrideSupportStatus::kMaterializedFallback,
        "incompatible_view_gradient", grad_output->Dims(),
        grad_output->Strides(), grad_output->StorageOffset());
    return {grad_output->Contiguous()->View(input_dims_)};
  }
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NoOpBackward"}, input_dims_, grad_output)};
}

}  // namespace infini_train::autograd
