#include "infini_train/include/autograd/transform.h"

#include "glog/logging.h"

#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (core::CanUseZeroCopyView(device)) {
    return {Tensor::MakeTransposeViewNoGrad(input, dim0_, dim1_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeForward"}, input, dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  if (core::CanUseZeroCopyView(device)) {
    return {Tensor::MakeTransposeViewNoGrad(grad_output, dim1_, dim0_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TransposeBackward"}, grad_output, dim0_, dim1_)};
}

bool Transpose::AcceptsNonContiguousInputs(
    Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type);
}

bool Transpose::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type);
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();
  auto view = Tensor::MakePermuteViewNoGrad(input, dims_);
  if (!view->IsContiguous() && !core::BackendSupportsContiguous(device)) {
    LOG(FATAL) << "Permute on backend " << input->GetDevice().ToString()
               << " produced a non-contiguous view, but the backend does not "
                  "register a 'Contiguous' kernel (see ISS-001).";
  }
  return {std::move(view)};
}

void Permute::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  inv_dims_.assign(static_cast<size_t>(ndim), 0);
  for (int64_t i = 0; i < ndim; ++i) {
    const int64_t raw_d = dims_[static_cast<size_t>(i)];
    const int64_t d = raw_d < 0 ? raw_d + ndim : raw_d;
    inv_dims_[static_cast<size_t>(d)] = i;
  }
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto device = grad_output->GetDevice().type();
  auto view = Tensor::MakePermuteViewNoGrad(grad_output, inv_dims_);
  if (!view->IsContiguous() && !core::BackendSupportsContiguous(device)) {
    LOG(FATAL) << "Permute::Backward on backend "
               << grad_output->GetDevice().ToString()
               << " produced a non-contiguous view, but the backend does not "
                  "register a 'Contiguous' kernel (see ISS-001).";
  }
  return {std::move(view)};
}

bool Permute::AcceptsNonContiguousInputs(
    Device::DeviceType device_type) const {
  return core::BackendSupportsContiguous(device_type);
}

bool Permute::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::BackendSupportsContiguous(device_type);
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask_, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask_)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, input, repeat_, dim_)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "SplitForward"}, input, split_size_, dim_)};
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto device = grad_outputs[0]->GetDevice();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      grad_outputs)};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, input_tensors, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(input_tensors, dim_)};
}

void Concat::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  for (auto input : input_tensors) {
    input_dims_list_.push_back(input->Dims());
  }
}

std::vector<std::shared_ptr<Tensor>> Concat::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_output, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (core::CanUseZeroCopyView(device)) {
    return {Tensor::MakeSliceViewNoGrad(input, starts_, ends_, steps_)};
  }
  std::vector<int64_t> ns, ne, nst, out_dims;
  Tensor::NormalizeSliceParams(input->Dims(), starts_, ends_, steps_, &ns, &ne,
                               &nst, &out_dims);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceForward"}, input, ns, ne, nst)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // FIXME(dcj): only input's dim need to be saved (kept for SliceBackward
  // kernel signature compatibility with read-only backend repos).
  const auto &input = input_tensors[0];
  std::vector<int64_t> out_dims;
  Tensor::NormalizeSliceParams(input->Dims(), starts_, ends_, steps_,
                               &norm_starts_, &norm_ends_, &norm_steps_,
                               &out_dims);
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  if (grad_output->NumElements() == 0) {
    auto grad_input = std::make_shared<Tensor>(
        input->Dims(), grad_output->Dtype(), grad_output->GetDevice());
    grad_input->Fill(0.0);
    return {grad_input};
  }

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, norm_starts_, norm_ends_,
      norm_steps_)};
}

bool Slice::AcceptsNonContiguousInputs(Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type);
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device = input->GetDevice().type();
  auto view = Tensor::MakeExpandViewNoGrad(input, target_dims_);
  if (!view->IsContiguous() && !core::BackendSupportsContiguous(device)) {
    LOG(FATAL) << "Expand on backend " << input->GetDevice().ToString()
               << " produced a non-contiguous broadcast view, but the backend "
                  "does not register a 'Contiguous' kernel (see ISS-001).";
  }
  return {std::move(view)};
}

void Expand::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_dims_ = input_tensors[0]->Dims();
  output_dims_ = output_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad = grad_outputs[0];
  const auto device = grad->GetDevice();
  const auto orig_dtype = grad->Dtype();

  if (input_dims_ == output_dims_) {
    return {grad};
  }

  // Empty expanded output (e.g., singleton 1 -> 0): sum over 0 elements is 0.
  if (grad->NumElements() == 0) {
    auto zero_grad = std::make_shared<Tensor>(input_dims_, orig_dtype, device);
    zero_grad->Fill(0.0);
    return {zero_grad};
  }

  // CPU SumForward kernel is FP32-only; upcast non-FP32 CPU grads for exact
  // accumulation and cast back to original dtype.
  const bool cpu_upcast =
      device.IsCPU() && orig_dtype != DataType::kFLOAT32;
  if (cpu_upcast) {
    grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  }

  const size_t lead = output_dims_.size() - input_dims_.size();
  for (size_t i = 0; i < lead; ++i) {
    if (grad->Dims()[0] == 1) {
      std::vector<int64_t> next_dims(grad->Dims().begin() + 1,
                                     grad->Dims().end());
      grad = Tensor::MakeViewNoGrad(grad, next_dims);
    } else {
      grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device.type(), "SumForward"}, grad, int64_t{0}, false);
    }
  }

  for (size_t j = 0; j < input_dims_.size(); ++j) {
    if (input_dims_[j] == 1 && grad->Dims()[j] != 1) {
      grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device.type(), "SumForward"}, grad, static_cast<int64_t>(j), true);
    }
  }

  if (cpu_upcast) {
    grad = std::make_shared<Tensor>(grad->To(orig_dtype));
  }
  CHECK(grad->Dims() == input_dims_)
      << "Expand::Backward shape mismatch after broadcast reduction.";
  return {grad};
}

bool Expand::AcceptsNonContiguousInputs(Device::DeviceType device_type) const {
  return core::BackendSupportsContiguous(device_type);
}

}  // namespace infini_train::autograd
