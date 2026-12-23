#include "infini_train/include/autograd/comm.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd::comm {
namespace {
// Gather concatenates flat buffers. Scatter needs the same restriction for
// its backward pass.
void CheckOuterDims(const Tensor &tensor, int64_t dim, const char *op) {
  for (int64_t d = 0; d < dim; ++d) {
    CHECK_EQ(tensor.Dims()[d], 1) << op << " along non-leading dim " << dim
                                  << " requires singleton outer dimensions";
  }
}
}  // namespace

AllGather::AllGather(const nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType), pg_(pg) {
  CHECK_NOTNULL(pg_);
}

std::vector<std::shared_ptr<Tensor>> AllGather::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_NOTNULL(input);
  auto output_shape = input->Dims();
  CHECK(!output_shape.empty());
  const auto size = layout::CheckedMul(output_shape[0], pg_->GetGroupSize());
  CHECK(size.has_value()) << "AllGather dimension overflow";
  output_shape[0] = *size;
  auto output = std::make_shared<Tensor>(output_shape, input->Dtype(),
                                         input->GetDevice());
  pg_->AllGather(output, input, false);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> AllGather::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return std::make_shared<ReduceScatter>(nn::parallel::comm::ReduceOpType::kSum,
                                         pg_)
      ->Apply(grad_outputs);
}

ReduceScatter::ReduceScatter(nn::parallel::comm::ReduceOpType reduce_op,
                             const nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType), reduce_op_(reduce_op), pg_(pg) {
  CHECK_NOTNULL(pg_);
}

std::vector<std::shared_ptr<Tensor>> ReduceScatter::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_NOTNULL(input);
  auto output_shape = input->Dims();
  CHECK(!output_shape.empty());
  CHECK_EQ(output_shape[0] % pg_->GetGroupSize(), 0);
  output_shape[0] /= pg_->GetGroupSize();
  auto output = std::make_shared<Tensor>(output_shape, input->Dtype(),
                                         input->GetDevice());
  pg_->ReduceScatter(output, input, reduce_op_, false);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> ReduceScatter::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  CHECK(reduce_op_ == nn::parallel::comm::ReduceOpType::kSum)
      << "ReduceScatter backward requires SUM reduction";
  return std::make_shared<AllGather>(pg_)->Apply(grad_outputs);
}

AlltoAll::AlltoAll(const nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType), pg_(pg) {
  CHECK_NOTNULL(pg_);
}

std::vector<std::shared_ptr<Tensor>> AlltoAll::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_NOTNULL(input);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  pg_->AlltoAll(output, input, false);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> AlltoAll::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return std::make_shared<AlltoAll>(pg_)->Apply(grad_outputs);
}

void CollectiveGradients::Save(
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  outputs_.clear();
  for (const auto &output : outputs) {
    CHECK_NOTNULL(output);
    outputs_.push_back({output->Dims(), output->Dtype(), output->GetDevice()});
  }
}

std::vector<std::shared_ptr<Tensor>> CollectiveGradients::Complete(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) const {
  CHECK_LE(grad_outputs.size(), outputs_.size());
  auto grads = grad_outputs;
  grads.resize(outputs_.size());
  for (size_t i = 0; i < grads.size(); ++i) {
    const auto &output = outputs_[i];
    if (grads[i]) {
      CHECK(grads[i]->GetDevice() == output.device &&
            grads[i]->Dims() == output.dims);
      grads[i] = layout::MaterializeContiguous(
          grads[i], LayoutEvent::kGateMaterialize, "CollectiveBackward",
          static_cast<int>(i));
      if (grads[i]->Dtype() != output.dtype) {
        grads[i] = grads[i]->NumElements() == 0
                       ? std::make_shared<Tensor>(output.dims, output.dtype,
                                                  output.device)
                       : std::make_shared<Tensor>(grads[i]->To(output.dtype));
      }
    } else {
      grads[i] =
          std::make_shared<Tensor>(output.dims, output.dtype, output.device);
      if (grads[i]->NumElements() != 0) {
        grads[i]->Fill(0.0f);
      }
    }
  }
  return grads;
}

Scatter::Scatter(const std::vector<Device> &target_gpus, int64_t dim,
                 const infini_train::nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType),
      target_gpus_(target_gpus),
      dim_(dim),
      pg_(pg ? pg
             : infini_train::nn::parallel::ProcessGroupFactory::Instance()
                   ->GetDefaultProcessGroup()) {}

std::vector<std::shared_ptr<Tensor>> Scatter::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  CHECK(!target_gpus_.empty());
  const auto &input = input_tensors[0];
  CHECK_NOTNULL(input);
  CHECK(!input->Dims().empty()) << "Scatter requires a non-scalar input";
  dim_ = layout::WrapDim(dim_, input->Dims().size());
  if (target_gpus_.size() > 1) {
    CheckOuterDims(*input, dim_, "Scatter");
  }
  auto dense = layout::MaterializeContiguous(
      input, LayoutEvent::kGateMaterialize, "ScatterForward", 0);
  return pg_->Scatter_(dense, target_gpus_, dim_);
}

void Scatter::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  gradients_.Save(output_tensors);
  input_device_ = input_tensors[0]->GetDevice();
}

std::vector<std::shared_ptr<Tensor>> Scatter::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<Gather>(input_device_, dim_, pg_)
      ->Apply(gradients_.Complete(grad_outputs));
}

Gather::Gather(Device target_device, int64_t dim,
               const infini_train::nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType),
      target_device_(target_device),
      dim_(dim),
      pg_(pg ? pg
             : infini_train::nn::parallel::ProcessGroupFactory::Instance()
                   ->GetDefaultProcessGroup()) {}

std::vector<std::shared_ptr<Tensor>> Gather::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(!input_tensors.empty());
  CHECK_NOTNULL(input_tensors[0]);
  const auto rank = input_tensors[0]->Dims().size();
  dim_ = layout::WrapDim(dim_, rank);
  unsqueezed_scalar_ = rank == 0;
  auto dense_inputs = input_tensors;
  for (size_t i = 0; i < dense_inputs.size(); ++i) {
    auto &tensor = dense_inputs[i];
    CHECK_NOTNULL(tensor);
    CHECK_EQ(tensor->Dims().size(), rank) << "Gather input rank mismatch";
    CHECK(tensor->Dtype() == input_tensors[0]->Dtype());
    if (input_tensors.size() > 1) {
      CheckOuterDims(*tensor, dim_, "Gather");
    }
    tensor = unsqueezed_scalar_ ? tensor->View({1})
                                : layout::MaterializeContiguous(
                                      tensor, LayoutEvent::kGateMaterialize,
                                      "GatherForward", i);
  }

  return {pg_->Gather(dense_inputs, target_device_, dim_)};
}

void Gather::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  gradients_.Save(output_tensors);
  input_gpus_.clear();
  input_sizes_.clear();
  const int64_t count = input_tensors.size();
  const int64_t size = output_tensors[0]->Dims()[dim_];
  bool balanced = true;
  for (const auto &tensor : input_tensors) {
    input_gpus_.push_back(tensor->GetDevice());
    const int64_t length = unsqueezed_scalar_ ? 1 : tensor->Dims()[dim_];
    const int64_t index = input_sizes_.size();
    balanced &= length == size / count + (index < size % count);
    input_sizes_.push_back(length);
  }
  if (balanced) {
    input_sizes_.clear();
  }
}

std::vector<std::shared_ptr<Tensor>> Gather::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto completed = gradients_.Complete(grad_outputs);
  // Gather also accepts partitions that a balanced scatter cannot reproduce.
  // Send those slices to their original devices without padding.
  if (!input_sizes_.empty()) {
    std::vector<std::shared_ptr<Tensor>> grads;
    int64_t offset = 0;
    for (size_t i = 0; i < input_sizes_.size(); ++i) {
      auto slice = completed[0]->Narrow(dim_, offset, input_sizes_[i]);
      grads.push_back(pg_->Scatter_(slice, {input_gpus_[i]}, dim_)[0]);
      offset += input_sizes_[i];
    }
    return grads;
  }
  auto grads =
      std::make_shared<Scatter>(input_gpus_, dim_, pg_)->Apply(completed);
  if (unsqueezed_scalar_) {
    for (auto &grad : grads) {
      grad = grad->View({});
    }
  }
  return grads;
}

Broadcast::Broadcast(const std::vector<Device> &target_gpus,
                     const infini_train::nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType),
      target_gpus_(target_gpus),
      pg_(pg ? pg
             : infini_train::nn::parallel::ProcessGroupFactory::Instance()
                   ->GetDefaultProcessGroup()) {}

std::vector<std::shared_ptr<Tensor>> Broadcast::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(!input_tensors.empty());
  if (target_gpus_.empty()) {
    return {};
  }

  CHECK_NOTNULL(input_tensors[0]);
  input_device_ = input_tensors[0]->GetDevice();
  auto inputs = input_tensors;
  for (size_t i = 0; i < inputs.size(); ++i) {
    CHECK_NOTNULL(inputs[i]);
    CHECK_EQ(inputs[i]->GetDevice(), input_device_);
    inputs[i] = layout::MaterializeContiguous(
        inputs[i], LayoutEvent::kGateMaterialize, "BroadcastForward", i);
  }

  auto outputs = pg_->BroadCast_(inputs);
  CHECK_EQ(outputs.size(), target_gpus_.size() * inputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &input = inputs[i % inputs.size()];
    CHECK_NOTNULL(outputs[i]);
    CHECK_EQ(outputs[i]->GetDevice(), target_gpus_[i / inputs.size()]);
    CHECK(outputs[i]->Dims() == input->Dims());
    CHECK(outputs[i]->Dtype() == input->Dtype());
  }
  return outputs;
}

void Broadcast::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  gradients_.Save(output_tensors);
  num_inputs_ = input_tensors.size();
}

std::vector<std::shared_ptr<Tensor>> Broadcast::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<ReduceAddCoalesced>(input_device_, num_inputs_, pg_)
      ->Apply(gradients_.Complete(grad_outputs));
}

ReduceAddCoalesced::ReduceAddCoalesced(
    Device destination, int64_t num_inputs,
    const infini_train::nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType),
      destination_(destination),
      num_inputs_(num_inputs),
      pg_(pg ? pg
             : infini_train::nn::parallel::ProcessGroupFactory::Instance()
                   ->GetDefaultProcessGroup()) {}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GT(num_inputs_, 0);
  CHECK(!input_tensors.empty());
  CHECK_EQ(input_tensors.size() % num_inputs_, 0);
  std::vector<std::vector<std::shared_ptr<Tensor>>> grads(input_tensors.size() /
                                                          num_inputs_);
  for (size_t i = 0; i < grads.size(); ++i) {
    for (int64_t j = 0; j < num_inputs_; ++j) {
      const auto &grad = input_tensors[i * num_inputs_ + j];
      CHECK_NOTNULL(grad);
      CHECK_EQ(grad->GetDevice(), input_tensors[i * num_inputs_]->GetDevice());
      CHECK(grad->Dims() == input_tensors[j]->Dims());
      CHECK(grad->Dtype() == input_tensors[j]->Dtype());
      grads[i].push_back(grad);
    }
  }
  return pg_->ReduceAddCoalesced(grads, destination_);
}

void ReduceAddCoalesced::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  gradients_.Save(output_tensors);
  target_gpus_.clear();
  for (size_t i = 0; i < input_tensors.size(); i += num_inputs_) {
    target_gpus_.push_back(input_tensors[i]->GetDevice());
  }
}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<Broadcast>(target_gpus_, pg_)
      ->Apply(gradients_.Complete(grad_outputs));
}
}  // namespace infini_train::autograd::comm
