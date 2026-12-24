#include "infini_train/include/autograd/matmul.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
bool Matmul::SupportsStridedInput(const Tensor &input) const {
  if (!input.GetDevice().IsCUDA()) return false;
  return Dispatcher::Instance().Call<bool>(
      {input.GetDevice().type(), "MatmulSupportsLayout"}, &input);
}

bool Matmul::SupportsStridedGradOutput(const Tensor &input) const {
  return SupportsStridedInput(input);
}

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  const auto device = input1->GetDevice().type();
  const char *kernel = "MatmulForward";
  if (transpose_other_) kernel = "MatmulForwardTransposedOther";
  if (interleave_heads_ && input1->GetDevice().IsCUDA()) {
    CHECK(!transpose_other_);
    kernel = "MatmulForwardInterleavedHeads";
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({device, kernel},
                                                               input1, input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];
  const auto &output = output_tensors[0];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = grad_output^T @ input1, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward({need_grad_input2 ? input1 : nullptr,
                        need_grad_input1 ? input2 : nullptr});
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
  out_features_ = output->Dims()[0];
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  // Both backward GEMMs consume the same converted upstream gradient.
  auto gemm_grad = grad_output;
  if (need_grad_input1 && need_grad_input2 &&
      grad_output->GetDevice().IsCUDA() && input1 && input2 &&
      input1->Dtype() == input2->Dtype() &&
      grad_output->Dtype() != input1->Dtype()) {
    gemm_grad = std::make_shared<Tensor>(grad_output->ToData(input1->Dtype()));
  }
  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, transpose_other_ ? "MatmulBackwardInputTransposedOther"
                                  : "MatmulBackwardInput"},
        input2, gemm_grad, input1_dims_);
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, transpose_other_ ? "MatmulBackwardOtherTransposedOther"
                                  : "MatmulBackwardOther"},
        input1, gemm_grad, input2_dims_);
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
