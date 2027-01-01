#include "infini_train/include/autograd/matmul.h"

#include <cstdlib>
#include <ostream>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/matmul.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  prepared_input1_.reset();
  prepared_input2_.reset();

  auto device = input1->GetDevice().type();
  // Older external Matmul kernels require packed inputs, but their Gemm
  // primitive already accepts leading dimensions and batch strides. Keep
  // registered native implementations (including CUDA) on their own path.
  const auto &dispatcher = Dispatcher::Instance();
  use_shared_gemm_ = input1->GetDevice().IsPrivateUse1() &&
                     input1->GetDevice() == input2->GetDevice() &&
                     input1->Dtype() == input2->Dtype() &&
                     (input1->Dtype() == DataType::kFLOAT32 ||
                      input1->Dtype() == DataType::kBFLOAT16) &&
                     dispatcher.HasKernel({device, "Gemm"}) &&
                     !dispatcher.HasKernel({device, "StridedCopy"}) &&
                     !dispatcher.HasKernel({device, "AttentionMatmulForward"});
  if (use_shared_gemm_) {
    auto a = input1;
    auto b = input2;
    if (input1->Dtype() == DataType::kBFLOAT16) {
      a = input1->ContiguousForOp("MatmulForward");
      b = input2->ContiguousForOp("MatmulForward");
      // Forward already requires these packed values. Save those same
      // buffers for backward, then release these members in SetupContext.
      if (ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1]) {
        prepared_input1_ = a;
      }
      if (!ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0]) {
        prepared_input2_ = b;
      }
    } else if (input2->Dtype() == DataType::kFLOAT32 &&
               input2->Dims().size() == 4 && input2->Strides()[2] == 1 &&
               input2->Strides()[3] > 1 && !input2->IsContiguous()) {
      // A transposed FP32 key can select another external BLAS reduction
      // order. Allow opt-in compatibility with the packed forward product
      // without replacing either saved tensor or changing backward.
      const auto *pack = std::getenv("INFINI_TRAIN_PACK_FP32_RHS");
      if (pack != nullptr && std::string_view(pack) == "1") {
        feedback::StrideFeedback::Instance().RecordDecision(
            "MatmulForward", "preserve external FP32 reduction order");
        b = input2->ContiguousForOp("MatmulForward");
      }
    }
    if (layout_ == OutputLayout::kInterleavedHeads &&
        input1->Dims().size() == 4) {
      return {kernels::AttentionMatmulForward(a, b)};
    }
    return {kernels::MatmulForward(a, b)};
  }
  if (layout_ == OutputLayout::kInterleavedHeads) {
    const bool four_dims = input1->Dims().size() == 4;
    if (four_dims &&
        Dispatcher::Instance().HasKernel({device, "AttentionMatmulForward"})) {
      return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "AttentionMatmulForward"}, input1, input2)};
    }
    feedback::StrideFeedback::Instance().RecordDecision(
        "AttentionMatmulForward",
        four_dims ? "backend kernel unavailable" : "expected rank four");
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MatmulForward"}, input1, input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = grad_output^T @ input1, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward(
      {need_grad_input2 ? (prepared_input1_ ? prepared_input1_ : input1)
                        : nullptr,
       need_grad_input1 ? (prepared_input2_ ? prepared_input2_ : input2)
                        : nullptr});
  prepared_input1_.reset();
  prepared_input2_.reset();
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  // Both products consume the same incoming gradient. Convert it once when
  // their compute types match, keeping FP32 accumulation for BF16 inputs.
  if ((use_shared_gemm_ || grad_output->GetDevice().IsCUDA()) && input1 &&
      input2 && input1->Dtype() == input2->Dtype() &&
      grad_output->Dtype() != input1->Dtype()) {
    grad_output = std::make_shared<Tensor>(grad_output->To(input1->Dtype()));
  }
  if (use_shared_gemm_) {
    if ((input1 && input1->Dtype() == DataType::kBFLOAT16) ||
        (input2 && input2->Dtype() == DataType::kBFLOAT16)) {
      // Both BF16 products require the packed legacy BLAS layout. Reuse
      // this copy when both input gradients consume a strided seed.
      grad_output = grad_output->ContiguousForOp("MatmulBackward");
    }
    if (need_grad_input1) {
      grad_input =
          kernels::MatmulBackwardInput(input2, grad_output, input1_dims_);
    }
    if (need_grad_input2) {
      grad_other =
          kernels::MatmulBackwardOther(input1, grad_output, input2_dims_);
    }
    return {grad_input, grad_other};
  }

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MatmulBackwardInput"}, input2, grad_output, input1_dims_);
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MatmulBackwardOther"}, input1, grad_output, input2_dims_);
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
