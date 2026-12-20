#include "infini_train/include/autograd/transform.h"

#include <algorithm>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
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

  const int64_t ndim = input->Dims().size();
  int64_t dim0 = dim0_ < 0 ? dim0_ + ndim : dim0_;
  int64_t dim1 = dim1_ < 0 ? dim1_ + ndim : dim1_;
  CHECK_GE(dim0, 0);
  CHECK_LT(dim0, ndim);
  CHECK_GE(dim1, 0);
  CHECK_LT(dim1, ndim);
  auto dims = input->Dims();
  auto strides = input->Strides();
  std::swap(dims[dim0], dims[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return {std::make_shared<Tensor>(*input, 0, dims, strides)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  const int64_t ndim = grad_output->Dims().size();
  int64_t dim0 = dim0_ < 0 ? dim0_ + ndim : dim0_;
  int64_t dim1 = dim1_ < 0 ? dim1_ + ndim : dim1_;
  auto dims = grad_output->Dims();
  auto strides = grad_output->Strides();
  std::swap(dims[dim0], dims[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return {std::make_shared<Tensor>(*grad_output, 0, dims, strides)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_GE(output_dims_.size(), input->Dims().size());

  auto dims = output_dims_;
  std::vector<int64_t> strides(dims.size(), 0);
  const int64_t rank_delta = dims.size() - input->Dims().size();
  for (int64_t dim = static_cast<int64_t>(dims.size()) - 1; dim >= 0; --dim) {
    const int64_t input_dim = dim - rank_delta;
    if (input_dim < 0) {
      CHECK_GE(dims[dim], 0);
      continue;
    }
    const int64_t input_size = input->Dims()[input_dim];
    if (dims[dim] == -1) {
      dims[dim] = input_size;
    }
    CHECK_GE(dims[dim], 0);
    if (dims[dim] == input_size) {
      strides[dim] = input->Strides()[input_dim];
    } else {
      CHECK_EQ(input_size, 1) << "Only singleton dimensions can be expanded";
      strides[dim] = 0;
    }
  }
  return {std::make_shared<Tensor>(*input, 0, dims, strides)};
}

void Expand::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_input = grad_outputs[0];
  const int64_t rank_delta = grad_input->Dims().size() - input_dims_.size();
  std::vector<int64_t> aligned_input_dims(grad_input->Dims().size(), 1);
  std::copy(input_dims_.begin(), input_dims_.end(),
            aligned_input_dims.begin() + rank_delta);
  for (int64_t dim = 0; dim < static_cast<int64_t>(aligned_input_dims.size());
       ++dim) {
    if (aligned_input_dims[dim] == 1 && grad_input->Dims()[dim] != 1) {
      grad_input = grad_input->Sum(dim, true);
    }
  }
  return {grad_input->Reshape(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto mask = input->GetDevice().type() == Device::DeviceType::kCUDA
                  ? mask_
                  : mask_->Contiguous();

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  auto mask = grad_output->GetDevice().type() == Device::DeviceType::kCUDA
                  ? mask_
                  : mask_->Contiguous();

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask)};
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

  CHECK_GT(split_size_, 0);
  CHECK_GE(dim_, 0);
  CHECK_LT(dim_, input->Dims().size());
  std::vector<std::shared_ptr<Tensor>> outputs;
  const size_t element_size = kDataTypeToSize.at(input->Dtype());
  for (int64_t start = 0; start < input->Dims()[dim_]; start += split_size_) {
    auto dims = input->Dims();
    dims[dim_] = std::min(split_size_, input->Dims()[dim_] - start);
    const size_t offset = start * input->Strides()[dim_] * element_size;
    outputs.push_back(
        std::make_shared<Tensor>(*input, offset, dims, input->Strides()));
  }
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  std::vector<std::shared_ptr<Tensor>> contiguous_grads;
  contiguous_grads.reserve(grad_outputs.size());
  for (const auto &grad_output : grad_outputs) {
    contiguous_grads.push_back(grad_output->Contiguous());
  }
  auto device = contiguous_grads[0]->GetDevice();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      contiguous_grads)};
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

  CHECK_EQ(starts_.size(), input->Dims().size());
  CHECK_EQ(ends_.size(), input->Dims().size());
  CHECK_EQ(steps_.size(), input->Dims().size());
  auto dims = input->Dims();
  auto strides = input->Strides();
  int64_t offset_elements = 0;
  for (int64_t dim = 0; dim < static_cast<int64_t>(dims.size()); ++dim) {
    CHECK_GT(steps_[dim], 0);
    CHECK_GE(starts_[dim], 0);
    CHECK_GE(ends_[dim], starts_[dim]);
    CHECK_LE(ends_[dim], input->Dims()[dim]);
    offset_elements += starts_[dim] * input->Strides()[dim];
    dims[dim] = (ends_[dim] - starts_[dim] + steps_[dim] - 1) / steps_[dim];
    strides[dim] *= steps_[dim];
  }
  const size_t offset = offset_elements * kDataTypeToSize.at(input->Dtype());
  return {std::make_shared<Tensor>(*input, offset, dims, strides)};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // FIXME(dcj): only input's dim need to be saved
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  auto grad_output = grad_outputs[0]->Contiguous();

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SliceBackward"}, grad_output, input, starts_, ends_, steps_)};
}

}  // namespace infini_train::autograd
