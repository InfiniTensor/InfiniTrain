#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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
    const std::vector<std::shared_ptr<Tensor>> &input_tensors, int32_t act_type,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd) {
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
      num_batches_tracked, act_type, false, pre_mean, pre_invstd);
  auto outputs =
      affine_ ? fn->Apply({input_tensors[0], parameters_[kParamWeightName],
                           parameters_[kParamBiasName]})
              : fn->Apply({input_tensors[0]});
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::ForwardWithAddActivation(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors, int32_t act_type,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd) {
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
      num_batches_tracked, act_type, true, pre_mean, pre_invstd);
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

std::vector<std::shared_ptr<Tensor>>
BatchNorm2d::ForwardWithPreBatchNormDepthwiseConv3x3Activation(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    BatchNorm2d *pre_bn, int64_t stride, int32_t act1_type, int32_t act2_type,
    const std::shared_ptr<Tensor> &pre_mean1,
    const std::shared_ptr<Tensor> &pre_invstd1) {
  CHECK_EQ(input_tensors.size(), 2);
  CHECK_NOTNULL(pre_bn);
  CHECK_EQ(pre_bn->is_training(), is_training());
  if (is_training() && pre_bn->track_running_stats_) {
    ++pre_bn->num_batches_tracked_;
  }
  if (is_training() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  const std::shared_ptr<Tensor> running_mean1 =
      pre_bn->track_running_stats_ ? pre_bn->buffers_[kBufferRunningMeanName]
                                   : nullptr;
  const std::shared_ptr<Tensor> running_var1 =
      pre_bn->track_running_stats_ ? pre_bn->buffers_[kBufferRunningVarName]
                                   : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked1 =
      (is_training() && pre_bn->track_running_stats_)
          ? pre_bn->buffers_[kBufferNumBatchesTrackedName]
          : nullptr;
  const std::shared_ptr<Tensor> running_mean2 =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const std::shared_ptr<Tensor> running_var2 =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const std::shared_ptr<Tensor> num_batches_tracked2 =
      (is_training() && track_running_stats_)
          ? buffers_[kBufferNumBatchesTrackedName]
          : nullptr;

  auto fn = std::make_shared<
      autograd::FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d>(
      stride, is_training(), pre_bn->momentum_, pre_bn->eps_, running_mean1,
      running_var1, num_batches_tracked1, act1_type, pre_bn->affine_, momentum_,
      eps_, running_mean2, running_var2, num_batches_tracked2, act2_type,
      affine_, pre_mean1, pre_invstd1);
  std::vector<std::shared_ptr<Tensor>> fn_inputs;
  fn_inputs.reserve(2 + (pre_bn->affine_ ? 2U : 0U) + (affine_ ? 2U : 0U));
  fn_inputs.push_back(input_tensors[0]);
  fn_inputs.push_back(input_tensors[1]);
  if (pre_bn->affine_) {
    fn_inputs.push_back(pre_bn->parameters_[kParamWeightName]);
    fn_inputs.push_back(pre_bn->parameters_[kParamBiasName]);
  }
  if (affine_) {
    fn_inputs.push_back(parameters_[kParamWeightName]);
    fn_inputs.push_back(parameters_[kParamBiasName]);
  }
  auto outputs = fn->Apply(fn_inputs);
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::ForwardWithConv3x3ReLU(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd, BatchNorm2d *post_bn,
    std::shared_ptr<Tensor> *out_post_mean,
    std::shared_ptr<Tensor> *out_post_invstd) {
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

  const bool fuse_post =
      (post_bn != nullptr && post_bn->is_training() &&
       out_post_mean != nullptr && out_post_invstd != nullptr);
  const std::shared_ptr<Tensor> post_rm =
      fuse_post ? post_bn->running_mean_buffer() : nullptr;
  const std::shared_ptr<Tensor> post_rv =
      fuse_post ? post_bn->running_var_buffer() : nullptr;
  const std::shared_ptr<Tensor> post_nbt =
      fuse_post ? post_bn->num_batches_tracked_buffer() : nullptr;

  auto fn = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
      is_training(), momentum_, eps_, running_mean, running_var,
      num_batches_tracked, pre_mean, pre_invstd, post_rm, post_rv, post_nbt,
      fuse_post ? post_bn->momentum() : 0.1f,
      fuse_post ? post_bn->eps() : 1e-5f, fuse_post);
  auto outputs = affine_ ? fn->Apply({input_tensors[0], input_tensors[1],
                                      parameters_[kParamWeightName],
                                      parameters_[kParamBiasName]})
                         : fn->Apply({input_tensors[0], input_tensors[1]});
  if (fuse_post) {
    auto [psm, psi] = fn->TakePostBnStats();
    *out_post_mean = std::move(psm);
    *out_post_invstd = std::move(psi);
  }
  return {outputs[0]};
}

std::shared_ptr<Tensor> BatchNorm2d::running_mean_buffer() const {
  return track_running_stats_ ? buffers_.at(kBufferRunningMeanName) : nullptr;
}

std::shared_ptr<Tensor> BatchNorm2d::running_var_buffer() const {
  return track_running_stats_ ? buffers_.at(kBufferRunningVarName) : nullptr;
}

std::shared_ptr<Tensor> BatchNorm2d::num_batches_tracked_buffer() const {
  return (is_training() && track_running_stats_)
             ? buffers_.at(kBufferNumBatchesTrackedName)
             : nullptr;
}

float BatchNorm2d::momentum() const { return momentum_; }

float BatchNorm2d::eps() const { return eps_; }
}  // namespace infini_train::nn
