#include "infini_train/include/autograd/transform.h"

#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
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
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  const int64_t norm_dim = dim_ < 0 ? dim_ + ndim : dim_;
  CHECK_GE(norm_dim, 0) << "RepeatInterleave: dim out of range: " << dim_;
  CHECK_LT(norm_dim, ndim) << "RepeatInterleave: dim out of range: " << dim_;

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, input, repeat_, norm_dim)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  const int64_t ndim = static_cast<int64_t>(input_dims_.size());
  norm_dim_ = dim_ < 0 ? dim_ + ndim : dim_;
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_,
      norm_dim_)};
}

bool RepeatInterleave::AcceptsNonContiguousInputs(
    Device::DeviceType device_type) const {
  return core::BackendSupportsStridedOp(device_type,
                                        core::StridedOp::kRepeatInterleave);
}

bool RepeatInterleave::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::BackendSupportsStridedOp(device_type,
                                        core::StridedOp::kRepeatInterleave);
}

std::vector<int64_t> Split::ResolveSections(
    const std::vector<int64_t> &input_dims, int64_t *norm_dim_out) const {
  const int64_t ndim = static_cast<int64_t>(input_dims.size());
  CHECK_GT(ndim, 0) << "Split: cannot split a 0-D scalar tensor.";
  int64_t norm_dim = dim_;
  if (norm_dim < 0) {
    norm_dim += ndim;
  }
  CHECK_GE(norm_dim, 0) << "Split: dim out of range (" << dim_ << " for rank "
                        << ndim << ").";
  CHECK_LT(norm_dim, ndim) << "Split: dim out of range (" << dim_
                           << " for rank " << ndim << ").";
  if (norm_dim_out != nullptr) {
    *norm_dim_out = norm_dim;
  }
  const int64_t dim_size = input_dims[static_cast<size_t>(norm_dim)];

  if (use_sections_) {
    __int128 sum = 0;
    for (int64_t sec : split_sections_) {
      CHECK_GE(sec, 0) << "Split: section size must be non-negative (got "
                       << sec << ").";
      sum += static_cast<__int128>(sec);
    }
    CHECK(sum == static_cast<__int128>(dim_size))
        << "Split: sum of split_sections does not match dim size (" << dim_size
        << ").";
    return split_sections_;
  }

  CHECK_GT(split_size_, 0) << "Split: split_size must be positive (got "
                           << split_size_ << ").";
  if (dim_size == 0) {
    // Matches PyTorch: torch.split(empty(0, ...), split_size, dim=0) returns a
    // single empty view with the same shape.
    return {0};
  }
  std::vector<int64_t> sections;
  for (int64_t start = 0; start < dim_size; start += split_size_) {
    sections.push_back(std::min(split_size_, dim_size - start));
  }
  return sections;
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &input_dims = input->Dims();
  int64_t norm_dim = 0;
  const auto sections = ResolveSections(input_dims, &norm_dim);

  const auto device = input->GetDevice().type();
  if (core::CanUseZeroCopyView(device)) {
    std::vector<std::shared_ptr<Tensor>> outputs;
    outputs.reserve(sections.size());
    std::vector<int64_t> starts(input_dims.size(), 0);
    std::vector<int64_t> ends = input_dims;
    const std::vector<int64_t> steps(input_dims.size(), 1);
    int64_t offset = 0;
    for (int64_t sec : sections) {
      starts[static_cast<size_t>(norm_dim)] = offset;
      ends[static_cast<size_t>(norm_dim)] = offset + sec;
      outputs.push_back(
          Tensor::MakeSliceViewNoGrad(input, starts, ends, steps));
      offset += sec;
    }
    return outputs;
  }

  // Legacy materializing fallback (INFINITRAIN_FORCE_LEGACY_VIEW=1 or backends
  // without a registered Contiguous kernel, e.g. read-only MACA).
  if (!use_sections_ && input_dims[static_cast<size_t>(norm_dim)] > 0 &&
      (device != Device::DeviceType::kCPU ||
       input->Dtype() == DataType::kFLOAT32)) {
    return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
        {device, "SplitForward"}, input, split_size_,
        static_cast<int>(norm_dim));
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(sections.size());
  std::vector<int64_t> starts(input_dims.size(), 0);
  std::vector<int64_t> ends = input_dims;
  const std::vector<int64_t> steps(input_dims.size(), 1);
  int64_t offset = 0;
  for (int64_t sec : sections) {
    auto out_dims = input_dims;
    out_dims[static_cast<size_t>(norm_dim)] = sec;
    if (sec == 0 || input->NumElements() == 0) {
      outputs.push_back(
          std::make_shared<Tensor>(out_dims, input->Dtype(),
                                   input->GetDevice()));
    } else {
      starts[static_cast<size_t>(norm_dim)] = offset;
      ends[static_cast<size_t>(norm_dim)] = offset + sec;
      outputs.push_back(Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "SliceForward"}, input, starts, ends, steps));
    }
    offset += sec;
  }
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  resolved_sections_ = ResolveSections(input_dims_, &norm_dim_);
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), resolved_sections_.size());

  std::shared_ptr<Tensor> first_grad = nullptr;
  bool has_null = false;
  for (const auto &g : grad_outputs) {
    if (g) {
      if (!first_grad) {
        first_grad = g;
      }
    } else {
      has_null = true;
    }
  }
  if (!first_grad) {
    return {nullptr};
  }

  const auto grad_device = first_grad->GetDevice();
  const auto grad_dtype = first_grad->Dtype();
  const auto dev_type = grad_device.type();

  int64_t total_input_numel = 1;
  for (int64_t d : input_dims_) {
    total_input_numel *= d;
  }
  if (total_input_numel == 0) {
    return {std::make_shared<Tensor>(input_dims_, grad_dtype, grad_device)};
  }

  if (resolved_sections_.size() == 1) {
    return {grad_outputs[0]};
  }

  if (!core::CanUseZeroCopyView(dev_type) && !use_sections_ && !has_null &&
      input_dims_[static_cast<size_t>(norm_dim_)] > 0 &&
      (dev_type != Device::DeviceType::kCPU ||
       grad_dtype == DataType::kFLOAT32)) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev_type, "SplitBackward"}, input_dims_, split_size_,
        static_cast<int>(norm_dim_), grad_outputs)};
  }

  // General path supporting arbitrary sections, 0-sized sections, partial
  // grad_outputs (unconsumed outputs receive zero gradient), and FP32/BF16 on
  // both CPU and CUDA via ConcatForward.
  std::vector<std::shared_ptr<Tensor>> full_grads;
  full_grads.reserve(resolved_sections_.size());
  for (size_t i = 0; i < resolved_sections_.size(); ++i) {
    if (grad_outputs[i]) {
      full_grads.push_back(grad_outputs[i]);
    } else {
      auto sec_dims = input_dims_;
      sec_dims[static_cast<size_t>(norm_dim_)] = resolved_sections_[i];
      auto zero_grad =
          std::make_shared<Tensor>(sec_dims, grad_dtype, grad_device);
      if (zero_grad->NumElements() > 0) {
        zero_grad->Fill(0.0);
      }
      full_grads.push_back(std::move(zero_grad));
    }
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {dev_type, "ConcatForward"}, full_grads, norm_dim_)};
}

bool Split::AcceptsNonContiguousInputs(Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type);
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
  num_inputs_ = input_tensors.size();
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto &grad_dims = grad_output->Dims();
  const int64_t grad_ndim = static_cast<int64_t>(grad_dims.size());
  const int64_t actual_dim = dim_ < 0 ? dim_ + grad_ndim : dim_;
  CHECK_GE(actual_dim, 0) << "Stack::Backward dim out of range: " << dim_;
  CHECK_LT(actual_dim, grad_ndim)
      << "Stack::Backward dim out of range: " << dim_;

  const int64_t num_inputs = grad_dims[static_cast<size_t>(actual_dim)];
  if (num_inputs_ > 0) {
    CHECK_EQ(static_cast<size_t>(num_inputs), num_inputs_);
  }

  const auto device = grad_output->GetDevice().type();
  const auto &needs_grad = ctx_.needs_input_grad();

  if (core::CanUseZeroCopyView(device) &&
      core::BackendSupportsStridedOp(device, core::StridedOp::kStackBackward)) {
    const auto &grad_strides = grad_output->Strides();
    const int64_t stack_stride = grad_strides[static_cast<size_t>(actual_dim)];
    const int64_t base_offset = grad_output->StorageOffset();

    std::vector<int64_t> new_strides;
    new_strides.reserve(grad_strides.size() - 1);
    for (int64_t d = 0; d < grad_ndim; ++d) {
      if (d != actual_dim) {
        new_strides.push_back(grad_strides[static_cast<size_t>(d)]);
      }
    }

    const bool is_empty = (grad_output->NumElements() == 0);
    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(static_cast<size_t>(num_inputs));
    for (int64_t i = 0; i < num_inputs; ++i) {
      if (!needs_grad.empty() && !needs_grad[static_cast<size_t>(i)]) {
        grads.push_back(nullptr);
        continue;
      }
      const int64_t elem_offset =
          is_empty ? base_offset : (base_offset + i * stack_stride);
      grads.push_back(Tensor::MakeStridedView(grad_output, input_dims_,
                                              new_strides, elem_offset));
    }
    return grads;
  }

  if (grad_output->NumElements() == 0) {
    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(static_cast<size_t>(num_inputs));
    for (int64_t i = 0; i < num_inputs; ++i) {
      if (!needs_grad.empty() && !needs_grad[static_cast<size_t>(i)]) {
        grads.push_back(nullptr);
      } else {
        grads.push_back(std::make_shared<Tensor>(
            input_dims_, grad_output->Dtype(), grad_output->GetDevice()));
      }
    }
    return grads;
  }

  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output);
}

bool Stack::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type) &&
         core::BackendSupportsStridedOp(device_type,
                                        core::StridedOp::kStackBackward);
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
  input_dims_ = input->Dims();
  std::vector<int64_t> out_dims;
  Tensor::NormalizeSliceParams(input_dims_, starts_, ends_, steps_,
                               &norm_starts_, &norm_ends_, &norm_steps_,
                               &out_dims);
  ctx_.SaveForBackward({input});
}

void Slice::OnEdgesWired() {
  if (next_functions().size() != 1) {
    return;
  }
  const auto &[parent_fn, parent_out_idx] = next_functions()[0];
  if (!parent_fn || std::dynamic_pointer_cast<AccumulateGrad>(parent_fn)) {
    return;
  }
  // Register pure value-only slice metadata on the logical parent node so
  // Layer 3 fused scatter can prove disjoint full coverage without holding
  // any shared_ptr back-reference.
  parent_fn->RegisterSliceConsumer(Function::SliceConsumerSpec{
      parent_out_idx, input_dims_, norm_starts_, norm_ends_, norm_steps_});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];
  const auto device = input->GetDevice().type();

  const auto mode = core::GetSliceBackwardMode();
  if (mode >= core::SliceBackwardMode::kShared &&
      core::BackendSupportsStridedOp(device, core::StridedOp::kSliceBackward) &&
      !HasBackwardPostHooks() && next_functions().size() == 1) {
    const auto &[parent_fn, parent_out_idx] = next_functions()[0];
    if (parent_fn && !std::dynamic_pointer_cast<AccumulateGrad>(parent_fn)) {
      if (parent_fn->TryAcceptDirectSliceGrad(parent_out_idx, grad_output,
                                              input_dims_, norm_starts_,
                                              norm_ends_, norm_steps_, mode)) {
        MarkDirectDeliveredInput(0);
        return {nullptr};
      }
    }
  }

  if (grad_output->NumElements() == 0) {
    auto grad_input = std::make_shared<Tensor>(
        input->Dims(), grad_output->Dtype(), grad_output->GetDevice());
    grad_input->Fill(0.0);
    return {grad_input};
  }

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, norm_starts_, norm_ends_,
      norm_steps_)};
}

bool Slice::AcceptsNonContiguousInputs(Device::DeviceType device_type) const {
  return core::CanUseZeroCopyView(device_type);
}

bool Slice::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::GetSliceBackwardMode() != core::SliceBackwardMode::kLegacy &&
         core::BackendSupportsStridedOp(device_type,
                                        core::StridedOp::kSliceBackward);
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

bool Expand::AcceptsNonContiguousGradOutputs(
    Device::DeviceType device_type) const {
  return core::BackendSupportsStridedOp(device_type,
                                        core::StridedOp::kReduction);
}

}  // namespace infini_train::autograd
