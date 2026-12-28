#include "infini_train/include/autograd/activations.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidForward"}, input)};
}

void Sigmoid::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Sigmoid::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidBackward"}, output, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0)
      << "SwiGLU expects an even last dimension";

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUForward"}, input)};
}

void SwiGLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
  grad_output_cast_dtype_.reset();
  if (input->GetDevice().type() == Device::DeviceType::kCUDA &&
      input->Dtype() == DataType::kBFLOAT16) {
    grad_output_cast_dtype_ = DataType::kBFLOAT16;
  }
}

std::optional<DataType> SwiGLU::RequiredGradOutputDtype(int output_idx,
                                                        int depth) const {
  if (output_idx != 0 || !grad_output_cast_dtype_.has_value() ||
      StrideFeedback::Instance().PureViewOnly()) {
    return std::nullopt;
  }
  const auto consumer = ConsumerGradInputDtype(0, depth + 1);
  if (consumer == grad_output_cast_dtype_) {
    return grad_output_cast_dtype_;
  }
  return std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    std::optional<DataType> out_dtype) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  const auto device = input->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  if (!StrideFeedback::Instance().PureViewOnly() && out_dtype.has_value() &&
      (*out_dtype == DataType::kBFLOAT16 || *out_dtype == DataType::kFLOAT16) &&
      PromoteDataTypes(input->Dtype(), grad_output->Dtype()) ==
          DataType::kFLOAT32 &&
      disp.HasKernel({device, "SwiGLUBackwardWithDtype"})) {
    const DataType target_dtype = *out_dtype;
    return {disp.Call<std::shared_ptr<Tensor>>(
        {device, "SwiGLUBackwardWithDtype"}, input, grad_output, target_dtype)};
  }
  return {disp.Call<std::shared_ptr<Tensor>>({device, "SwiGLUBackward"}, input,
                                             grad_output)};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, std::nullopt);
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, ConsumerGradInputDtype(0));
}

std::vector<std::shared_ptr<Tensor>> NewGELU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  const DataType in_dtype = input->Dtype();
  DataType out_dtype =
      (GetCurrentAutocastContext().enabled &&
       (in_dtype == DataType::kBFLOAT16 || in_dtype == DataType::kFLOAT16))
          ? DataType::kFLOAT32
          : in_dtype;
  if (out_dtype_.has_value() &&
      (*out_dtype_ == in_dtype || *out_dtype_ == DataType::kFLOAT32)) {
    out_dtype = *out_dtype_;
  }
  const auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NewGELUForward"}, input, out_dtype)};
}

void NewGELU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
  grad_output_cast_dtype_.reset();
  if (input->GetDevice().type() == Device::DeviceType::kCUDA &&
      (input->Dtype() == DataType::kBFLOAT16 ||
       input->Dtype() == DataType::kFLOAT16)) {
    grad_output_cast_dtype_ = input->Dtype();
  }
}

std::optional<DataType> NewGELU::RequiredGradOutputDtype(int output_idx,
                                                         int depth) const {
  if (output_idx != 0 || !grad_output_cast_dtype_.has_value() ||
      StrideFeedback::Instance().PureViewOnly()) {
    return std::nullopt;
  }
  const auto consumer = ConsumerGradInputDtype(0, depth + 1);
  if (consumer == grad_output_cast_dtype_) {
    return grad_output_cast_dtype_;
  }
  return std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> NewGELU::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    std::optional<DataType> out_dtype) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  const auto device = input->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  if (out_dtype.has_value() &&
      (*out_dtype == DataType::kBFLOAT16 || *out_dtype == DataType::kFLOAT16) &&
      PromoteDataTypes(input->Dtype(), grad_output->Dtype()) ==
          DataType::kFLOAT32 &&
      disp.HasKernel({device, "NewGELUBackwardWithDtype"})) {
    const DataType target_dtype = *out_dtype;
    return {
        disp.Call<std::shared_ptr<Tensor>>({device, "NewGELUBackwardWithDtype"},
                                           input, grad_output, target_dtype)};
  }
  return {disp.Call<std::shared_ptr<Tensor>>({device, "NewGELUBackward"}, input,
                                             grad_output)};
}

std::vector<std::shared_ptr<Tensor>> NewGELU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, std::nullopt);
}

std::vector<std::shared_ptr<Tensor>> NewGELU::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, ConsumerGradInputDtype(0));
}
}  // namespace infini_train::autograd
