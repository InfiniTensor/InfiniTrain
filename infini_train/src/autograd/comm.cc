#include "infini_train/include/autograd/comm.h"

#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::autograd::comm {

AllGather::AllGather(const nn::parallel::ProcessGroup *pg)
    : autograd::Function(kType), pg_(pg) {
  CHECK_NOTNULL(pg_);
}

std::vector<std::shared_ptr<Tensor>> AllGather::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = utils::EnsureLayout(
      "Comm::AllGather", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);
  auto output_shape = input->Dims();
  CHECK(!output_shape.empty());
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
  const auto input = utils::EnsureLayout(
      "Comm::ReduceScatter", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);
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
  const auto input = utils::EnsureLayout(
      "Comm::AlltoAll", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);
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
  const auto input = utils::EnsureLayout(
      "Comm::Scatter", input_tensors[0],
      utils::StrideSupportLevel::kContiguousOnly);
  std::vector<std::shared_ptr<Tensor>> output_tensors;
  output_tensors = pg_->Scatter_(input, target_gpus_, dim_);
  return output_tensors;
}

void Scatter::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_device_ = input_tensors[0]->GetDevice();
}

std::vector<std::shared_ptr<Tensor>> Scatter::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<Gather>(input_device_, dim_)->Apply(grad_outputs);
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

  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  for (const auto &tensor : input_tensors) {
    contig_inputs.push_back(utils::EnsureLayout(
        "Comm::Gather", tensor, utils::StrideSupportLevel::kContiguousOnly));
  }
  return {pg_->Gather(contig_inputs, target_device_, dim_)};
}

void Gather::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  for (const auto &tensor : input_tensors) {
    input_gpus_.push_back(tensor->GetDevice());
  }
}

std::vector<std::shared_ptr<Tensor>> Gather::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  // TODO(dcj): do squeeze here if unsqueezed_scalar_ is true
  return std::make_shared<Scatter>(std::vector<Device>{input_gpus_}, dim_)
      ->Apply(grad_outputs);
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
  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  for (const auto &tensor : input_tensors) {
    contig_inputs.push_back(utils::EnsureLayout(
        "Comm::Broadcast", tensor,
        utils::StrideSupportLevel::kContiguousOnly));
  }
  return pg_->BroadCast_(contig_inputs);
}

void Broadcast::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  num_inputs_ = input_tensors.size();
}

std::vector<std::shared_ptr<Tensor>> Broadcast::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return std::make_shared<ReduceAddCoalesced>(input_device_, num_inputs_)
      ->Apply(grad_outputs);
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
      tensor_reshaped[device_idx][tensor_idx] = utils::EnsureLayout(
          "Comm::ReduceAddCoalesced",
          input_tensors[device_idx * num_inputs_ + tensor_idx],
          utils::StrideSupportLevel::kContiguousOnly);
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
  return std::make_shared<Broadcast>(target_gpus_)->Apply(grad_outputs);
}
}  // namespace infini_train::autograd::comm
