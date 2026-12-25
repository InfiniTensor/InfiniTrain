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
  CHECK_GT(num_features_, 0) << "BatchNorm2d: num_features must be > 0";
  CHECK_GT(eps_, 0.0f) << "BatchNorm2d: eps must be > 0";
  CHECK_GE(momentum_, 0.0f) << "BatchNorm2d: momentum must be >= 0";
  CHECK_LE(momentum_, 1.0f) << "BatchNorm2d: momentum must be <= 1";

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
    RegisterBuffer(kBufferRunningMeanName,
                   std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                            DataType::kFLOAT32, device_),
                   /*persistent=*/true);
    RegisterBuffer(kBufferRunningVarName,
                   std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                            DataType::kFLOAT32, device_),
                   /*persistent=*/true);
  }
  ResetParameters();
}

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device)
    : BatchNorm2d(num_features, eps, momentum, /*affine=*/true,
                  /*track_running_stats=*/true, device) {}

void BatchNorm2d::ResetRunningStats() {
  if (track_running_stats_) {
    init::Zeros(buffers_.at(kBufferRunningMeanName));
    init::Ones(buffers_.at(kBufferRunningVarName));
    num_batches_tracked_ = 0;
  }
}

void BatchNorm2d::ResetParameters() {
  ResetRunningStats();
  if (affine_) {
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "BatchNorm2d::Forward expects exactly 1 input tensor";
  const bool bn_training = IsTraining() || !track_running_stats_;
  if (IsTraining() && track_running_stats_) {
    ++num_batches_tracked_;
  }
  auto running_mean =
      track_running_stats_ ? buffers_.at(kBufferRunningMeanName) : nullptr;
  auto running_var =
      track_running_stats_ ? buffers_.at(kBufferRunningVarName) : nullptr;
  auto outputs =
      std::make_shared<autograd::BatchNorm2d>(running_mean, running_var,
                                              bn_training, momentum_, eps_)
          ->Apply(
              affine_
                  ? std::vector<
                        std::shared_ptr<Tensor>>{input_tensors[0],
                                                 parameters_[kParamWeightName],
                                                 parameters_[kParamBiasName]}
                  : std::vector<std::shared_ptr<Tensor>>{input_tensors[0]});
  return {outputs[0]};
}

int64_t BatchNorm2d::num_features() const { return num_features_; }

float BatchNorm2d::eps() const { return eps_; }

float BatchNorm2d::momentum() const { return momentum_; }

bool BatchNorm2d::affine() const { return affine_; }

bool BatchNorm2d::track_running_stats() const { return track_running_stats_; }

int64_t BatchNorm2d::num_batches_tracked() const {
  return num_batches_tracked_;
}

}  // namespace infini_train::nn
