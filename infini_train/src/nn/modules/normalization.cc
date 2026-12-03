#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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
  init::Ones(parameters_[kParamWeightName]);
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
    // Buffers, not parameters: they are part of StateDict() (so checkpoints
    // and PyTorch weights round-trip) but Optimizer never sees them.
    buffers_[kBufferRunningMeanName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferRunningVarName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    // torch.nn.BatchNorm2d registers num_batches_tracked as a 0-dim int64
    // tensor. Shape and dtype are part of the StateDict contract (LoadStateDict
    // validates both), so they must match PyTorch exactly.
    buffers_[kBufferNumBatchesTrackedName] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device_);
  }

  ResetParameters();
}

void BatchNorm2d::ResetParameters() {
  // torch.nn.BatchNorm2d.reset_parameters()
  if (affine_) {
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
  if (track_running_stats_) {
    init::Zeros(buffers_[kBufferRunningMeanName]);
    init::Ones(buffers_[kBufferRunningVarName]);
    // init::Zeros/Ones only accept float32; the counter is int64.
    buffers_[kBufferNumBatchesTrackedName]->Fill(0);
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK(input != nullptr) << "BatchNorm2d input must not be null";
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(input->Dims()[1], num_features_);

  // PyTorch rule: without running statistics the layer always behaves as if it
  // were in training mode, regardless of Module::Train().
  const bool training = is_training() || !track_running_stats_;

  // The autograd Function takes five positional slots; disabled entries are
  // nullptr so that the slots never shift. Dropping running_mean/var when
  // affine is false used to feed them into the weight/bias slots.
  std::vector<std::shared_ptr<Tensor>> operands(5);
  operands[0] = input;
  if (affine_) {
    operands[1] = parameters_.at(kParamWeightName);
    operands[2] = parameters_.at(kParamBiasName);
  }
  if (track_running_stats_) {
    operands[3] = buffers_.at(kBufferRunningMeanName);
    operands[4] = buffers_.at(kBufferRunningVarName);
  }

  // torch.nn.modules.batchnorm._BatchNorm.forward increments the counter once
  // per training forward, before the normalization op. The buffer has no
  // gradient, so it is updated through a plain kernel rather than autograd.
  if (training && track_running_stats_) {
    auto device = input->GetDevice();
    Dispatcher::Instance().Call<void>(
        {device.type(), "IncrementNumBatchesTracked"},
        buffers_.at(kBufferNumBatchesTrackedName));
  }

  auto outputs =
      std::make_shared<autograd::BatchNorm2d>(eps_, momentum_, training)
          ->Apply(operands);

  // The autograd function also returns the batch statistics used for backward;
  // callers only ever see the normalized activations.
  CHECK_EQ(outputs.size(), 3);
  return {outputs[0]};
}

bool BatchNorm2d::has_affine() const { return affine_; }

bool BatchNorm2d::track_running_stats() const { return track_running_stats_; }

int64_t BatchNorm2d::num_features() const { return num_features_; }

float BatchNorm2d::eps() const { return eps_; }

float BatchNorm2d::momentum() const { return momentum_; }
}  // namespace infini_train::nn
