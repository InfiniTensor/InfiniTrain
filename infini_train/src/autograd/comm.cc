#include "infini_train/include/autograd/comm.h"

#include <cstddef>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd::comm {
namespace {

std::vector<OutputMetadata> OutputMetadataFor(
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  std::vector<OutputMetadata> metadata;
  metadata.reserve(outputs.size());
  for (const auto &output : outputs) {
    metadata.push_back({output->Dims(), output->Dtype(), output->GetDevice()});
  }
  return metadata;
}

std::vector<std::shared_ptr<Tensor>> CompleteGradients(
    std::vector<std::shared_ptr<Tensor>> grads,
    const std::vector<OutputMetadata> &metadata, size_t inputs_per_rank) {
  CHECK_EQ(grads.size(), metadata.size());
  for (size_t i = 0; i < grads.size(); ++i) {
    const auto &[dims, dtype, device] = metadata[i];
    if (!grads[i]) {
      grads[i] = std::make_shared<Tensor>(dims, dtype, device);
      grads[i]->Fill(0.0f);
    } else {
      CHECK(grads[i]->Dims() == dims && grads[i]->GetDevice() == device);
    }
  }
  // Each collective needs one dtype per input across all participating ranks.
  // Preserve wider upstream gradients from mixed-precision GEMMs.
  CHECK_GT(inputs_per_rank, 0);
  CHECK_EQ(grads.size() % inputs_per_rank, 0);
  for (size_t j = 0; j < inputs_per_rank && j < grads.size(); ++j) {
    auto dtype = grads[j]->Dtype();
    for (size_t i = j + inputs_per_rank; i < grads.size(); i += inputs_per_rank)
      dtype = PromoteDataTypes(dtype, grads[i]->Dtype());
    for (size_t i = j; i < grads.size(); i += inputs_per_rank) {
      if (grads[i]->Dtype() != dtype)
        grads[i] = std::make_shared<Tensor>(grads[i]->To(dtype));
    }
  }
  return grads;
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
  auto output_shape = input->Dims();
  CHECK(!output_shape.empty());
  if (output_shape[0] >
      std::numeric_limits<int64_t>::max() / pg_->GetGroupSize()) {
    throw std::overflow_error("AllGather dimension exceeds int64");
  }
  output_shape[0] *= pg_->GetGroupSize();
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
  const auto &input = input_tensors[0];
  std::vector<std::shared_ptr<Tensor>> output_tensors;
  output_tensors = pg_->Scatter_(input, target_gpus_, dim_);
  return output_tensors;
}

void Scatter::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_device_ = input_tensors[0]->GetDevice();
  output_metadata_ = OutputMetadataFor(output_tensors);
}

std::vector<std::shared_ptr<Tensor>> Scatter::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<Gather>(input_device_, dim_, pg_)
      ->Apply(CompleteGradients(grad_outputs, output_metadata_, 1));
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
  for (const auto &tensor : input_tensors) {
    CHECK_NE(static_cast<int>(tensor->GetDevice().type()),
             static_cast<int>(Device::DeviceType::kCPU))
        << "Gather function not implemented for CPU tensors";
  }
  if (dim_ == 0 && input_tensors[0]->Dims().size() == 0) {
    // FIXME(dcj): Here it is assumed that all tensors involved in the gather
    // operation have the same shape.
    unsqueezed_scalar_ = true;
    LOG(WARNING) << "Was asked to gather along dimension 0, but all "
                    "input tensors were scalars; will instead unsqueeze "
                    "and return a vector.";
    // TODO(dcj): do unsqueeze here
  } else {
    unsqueezed_scalar_ = false;
  }

  return {pg_->Gather(input_tensors, target_device_, dim_)};
}

void Gather::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_gpus_.clear();
  input_sizes_.clear();
  const auto dim = layout::NormalizeDim(dim_, output_tensors[0]->Dims().size());
  for (const auto &tensor : input_tensors) {
    input_gpus_.push_back(tensor->GetDevice());
    input_sizes_.push_back(unsqueezed_scalar_ ? 1 : tensor->Dims()[dim]);
  }
}

std::vector<std::shared_ptr<Tensor>> Gather::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  // TODO(dcj): do squeeze here if unsqueezed_scalar_ is true
  CHECK_EQ(grad_outputs.size(), 1);
  // The gradient belongs to the Gather destination, which need not have
  // contributed an input shard.
  if (!grad_outputs[0] || grad_outputs[0]->GetDevice() != target_device_) {
    throw std::invalid_argument("Gather gradient must be on the destination");
  }
  return pg_->ScatterWithSizes(grad_outputs[0], input_gpus_, dim_,
                               input_sizes_);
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
  if (target_gpus_.size() == 0) {
    return {};
  }

  input_device_ = input_tensors[0]->GetDevice();

  for (const auto &tensor : input_tensors) {
    CHECK(!tensor->GetDevice().IsCPU())
        << "Broadcast function not implemented for CPU tensors";
    CHECK(tensor->GetDevice().type() == input_device_.type())
        << "Broadcast function not implemented for tensors on different device "
           "type";
  }

  // TODO(dcj): mark non differentiable
  return pg_->BroadCast_(input_tensors);
}

void Broadcast::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  num_inputs_ = input_tensors.size();
  output_metadata_ = OutputMetadataFor(output_tensors);
}

std::vector<std::shared_ptr<Tensor>> Broadcast::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<ReduceAddCoalesced>(input_device_, num_inputs_, pg_)
      ->Apply(CompleteGradients(grad_outputs, output_metadata_, num_inputs_));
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
  std::vector<std::vector<std::shared_ptr<Tensor>>> tensor_reshaped(
      input_tensors.size() / num_inputs_);
  for (auto device_idx = 0; device_idx < input_tensors.size() / num_inputs_;
       ++device_idx) {
    tensor_reshaped[device_idx].resize(num_inputs_);
    for (auto tensor_idx = 0; tensor_idx < num_inputs_; ++tensor_idx) {
      tensor_reshaped[device_idx][tensor_idx] =
          input_tensors[device_idx * num_inputs_ + tensor_idx];
    }
  }

  return pg_->ReduceAddCoalesced(tensor_reshaped, destination_);
}

void ReduceAddCoalesced::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  for (const auto &tensor : input_tensors) {
    target_gpus_.push_back(tensor->GetDevice());
  }
}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<Broadcast>(target_gpus_, pg_)->Apply(grad_outputs);
}
}  // namespace infini_train::autograd::comm
