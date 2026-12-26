#include "infini_train/include/autograd/matmul.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_blas.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

#ifndef USE_CUDA
  if (input1 && input2 && input1->Dtype() == input2->Dtype() &&
      kernels::common::ShouldUsePrivateUse1MatmulGemm(
          input1->GetDevice(), input1->Dtype(), "MatmulForward")) {
    return {kernels::common::MatmulForward(input1, input2)};
  }
#endif
  auto device = input1->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MatmulForward"}, input1, input2)};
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

  if (!need_grad_input1 && !need_grad_input2) return {nullptr, nullptr};
  CHECK(!need_grad_input1 || input2) << "Missing saved right operand";
  CHECK(!need_grad_input2 || input1) << "Missing saved left operand";
  const bool forward_autocast_enabled = ctx_.forward_autocast_context().enabled;
  const auto input1_dtype = input1 ? input1->Dtype() : input2->Dtype();
  const auto input2_dtype = input2 ? input2->Dtype() : input1->Dtype();
  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  auto gemm_grad = grad_output;
  if (input1_dtype == input2_dtype && grad_output->Dtype() != input1_dtype) {
    gemm_grad = std::make_shared<Tensor>(grad_output->To(input1_dtype));
  }
  if (need_grad_input1) {
#ifndef USE_CUDA
    if (kernels::common::ShouldUsePrivateUse1MatmulGemm(
            gemm_grad->GetDevice(), input2->Dtype(), "MatmulBackwardInput")) {
      grad_input =
          kernels::common::MatmulBackwardInput(input2, gemm_grad, input1_dims_);
    } else
#endif
    {
      grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardInput"}, input2, gemm_grad, input1_dims_);
    }
  }
  if (need_grad_input2) {
    ReleaseBackwardInputs(grad_outputs);
    saved_tensors[1].reset();
#ifndef USE_CUDA
    if (kernels::common::ShouldUsePrivateUse1MatmulGemm(
            gemm_grad->GetDevice(), input1->Dtype(), "MatmulBackwardOther")) {
      grad_other =
          kernels::common::MatmulBackwardOther(input1, gemm_grad, input2_dims_);
    } else
#endif
    {
      grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardOther"}, input1, gemm_grad, input2_dims_);
    }
  }

  // An autocast GEMM can carry FP32 accumulation back to its FP32 inputs.
  // With explicit BF16 operands the next operation receives BF16 gradients.
  if (!forward_autocast_enabled) {
    if (grad_input && grad_input->Dtype() != input1_dtype) {
      grad_input = std::make_shared<Tensor>(grad_input->To(input1_dtype));
    }
    if (grad_other && grad_other->Dtype() != input2_dtype) {
      grad_other = std::make_shared<Tensor>(grad_other->To(input2_dtype));
    }
  }
  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
