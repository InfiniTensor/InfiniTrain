#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
LayerNorm::LayerNorm(const std::vector<int64_t> &normalized_shape, float eps,
                     Device device)
    : CloneableModule(kType), eps_(eps) {
  device_ = device;

  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(normalized_shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(normalized_shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (parallel::global::GetSequenceParallelEnabled()) {
    parameters_[kParamWeightName]->set_sequence_parallel(true);
    parameters_[kParamBiasName]->set_sequence_parallel(true);
  }
  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto outputs = std::make_shared<autograd::LayerNorm>(eps_)->Apply(
      {input_tensors[0], parameters_[kParamWeightName],
       parameters_[kParamBiasName]});
  return {outputs[0]};
}

void LayerNorm::ResetParameters() {
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);
}

RMSNorm::RMSNorm(int64_t dim, float eps, Device device)
    : CloneableModule(kType), eps_(eps) {
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(std::vector<int64_t>{dim}, DataType::kFLOAT32,
                               device)
          ->RequiresGrad();
  if (parallel::global::GetSequenceParallelEnabled()) {
    parameters_[kParamWeightName]->set_sequence_parallel(true);
  }
  nn::init::Ones(parameters_[kParamWeightName]);
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  // broadcasted Mul([4, 64, 2048] * [4, 64, 1])
  auto norm =
      x[0] *
      function::Rsqrt(function::Mean(function::Pow(x[0], 2), -1, true) + eps_);
  return {norm * parameters_[kParamWeightName]};
}

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         bool affine, bool track_running_stats, Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum),
      affine_(affine),
      track_running_stats_(track_running_stats) {
  CHECK_GT(num_features_, 0);
  device_ = device;

  if (affine_) {
    parameters_[kParamWeightName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  if (track_running_stats_) {
    buffers_[kBufferRunningMeanName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferRunningVarName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferNumBatchesTrackedName] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device_);
  }
  ResetParameters();
  ResetRunningStats();
}

void BatchNorm2d::ResetParameters() {
  if (affine_) {
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
}

void BatchNorm2d::ResetRunningStats() {
  if (track_running_stats_) {
    init::Zeros(buffers_[kBufferRunningMeanName]);
    init::Ones(buffers_[kBufferRunningVarName]);
    num_batches_tracked_ = 0;
    buffers_[kBufferNumBatchesTrackedName]->Fill(num_batches_tracked_);
  }
}

void BatchNorm2d::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  Module::LoadStateDict(state_dict);
  if (track_running_stats_ && buffers_.contains(kBufferNumBatchesTrackedName)) {
    const Tensor tracked_cpu =
        buffers_.at(kBufferNumBatchesTrackedName)->To(Device());
    num_batches_tracked_ = *static_cast<const int64_t *>(tracked_cpu.DataPtr());
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return ForwardWithActivation(input_tensors, 0);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::ForwardWithActivation(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    int32_t act_type) {
  CHECK_EQ(input_tensors.size(), 1);
  if (is_training() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  const std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked =
      (is_training() && track_running_stats_)
          ? buffers_[kBufferNumBatchesTrackedName]
          : nullptr;

  auto fn = std::make_shared<autograd::BatchNorm2d>(
      is_training(), momentum_, eps_, running_mean, running_var,
      num_batches_tracked, act_type);
  auto outputs =
      affine_ ? fn->Apply({input_tensors[0], parameters_[kParamWeightName],
                           parameters_[kParamBiasName]})
              : fn->Apply({input_tensors[0]});
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::ForwardWithAddActivation(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    int32_t act_type) {
  CHECK_EQ(input_tensors.size(), 2);
  if (is_training() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  const std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked =
      (is_training() && track_running_stats_)
          ? buffers_[kBufferNumBatchesTrackedName]
          : nullptr;

  auto fn = std::make_shared<autograd::BatchNorm2d>(
      is_training(), momentum_, eps_, running_mean, running_var,
      num_batches_tracked, act_type, true);
  auto outputs = affine_ ? fn->Apply({input_tensors[0], input_tensors[1],
                                      parameters_[kParamWeightName],
                                      parameters_[kParamBiasName]})
                         : fn->Apply({input_tensors[0], input_tensors[1]});
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>>
BatchNorm2d::ForwardWithDepthwiseConv3x3Activation(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors, int64_t stride,
    int32_t act_type) {
  CHECK_EQ(input_tensors.size(), 2);
  if (is_training() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  const std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked =
      (is_training() && track_running_stats_)
          ? buffers_[kBufferNumBatchesTrackedName]
          : nullptr;

  auto fn = std::make_shared<autograd::FusedDepthwiseConv3x3BatchNorm2d>(
      stride, is_training(), momentum_, eps_, running_mean, running_var,
      num_batches_tracked, act_type);
  auto outputs = affine_ ? fn->Apply({input_tensors[0], input_tensors[1],
                                      parameters_[kParamWeightName],
                                      parameters_[kParamBiasName]})
                         : fn->Apply({input_tensors[0], input_tensors[1]});
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::ForwardWithConv3x3ReLU(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  if (is_training() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  const std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked =
      (is_training() && track_running_stats_)
          ? buffers_[kBufferNumBatchesTrackedName]
          : nullptr;

  auto fn = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
      is_training(), momentum_, eps_, running_mean, running_var,
      num_batches_tracked);
  auto outputs = affine_ ? fn->Apply({input_tensors[0], input_tensors[1],
                                      parameters_[kParamWeightName],
                                      parameters_[kParamBiasName]})
                         : fn->Apply({input_tensors[0], input_tensors[1]});
  return {outputs[0]};
}
}  // namespace infini_train::nn
