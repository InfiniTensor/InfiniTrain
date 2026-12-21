#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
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
  CHECK_GT(eps_, 0.0f);
  CHECK_GE(momentum_, 0.0f);
  CHECK_LE(momentum_, 1.0f);
  device_ = device;
  const std::vector<int64_t> shape{num_features_};
  if (affine_) {
    parameters_[kParamWeightName] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
            ->RequiresGrad();
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
  if (track_running_stats_) {
    buffers_[kRunningMeanName] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
    buffers_[kRunningVarianceName] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
    buffers_[kRunningMeanName]->Fill(0.0f);
    buffers_[kRunningVarianceName]->Fill(1.0f);
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(input->Dims()[1], num_features_);

  std::shared_ptr<Tensor> mean;
  std::shared_ptr<Tensor> variance;
  if (is_training() || !track_running_stats_) {
    mean = input->Mean(0, true)->Mean(2, true)->Mean(3, true);
    auto centered = input->Sub(mean);
    variance =
        centered->Mul(centered)->Mean(0, true)->Mean(2, true)->Mean(3, true);

    if (track_running_stats_) {
      autograd::NoGradGuard no_grad;
      auto running_mean =
          buffers_[kRunningMeanName]
              ->Mul(1.0f - momentum_)
              ->Add(mean->View({num_features_})->Mul(momentum_));
      const int64_t sample_count =
          input->Dims()[0] * input->Dims()[2] * input->Dims()[3];
      auto unbiased_variance = variance->View({num_features_});
      if (sample_count > 1) {
        unbiased_variance = unbiased_variance->Mul(
            static_cast<float>(sample_count) / (sample_count - 1));
      }
      auto running_variance = buffers_[kRunningVarianceName]
                                  ->Mul(1.0f - momentum_)
                                  ->Add(unbiased_variance->Mul(momentum_));
      buffers_[kRunningMeanName]->CopyFrom(running_mean);
      buffers_[kRunningVarianceName]->CopyFrom(running_variance);
    }
  } else {
    mean = buffers_[kRunningMeanName]->View({1, num_features_, 1, 1});
    variance = buffers_[kRunningVarianceName]->View({1, num_features_, 1, 1});
  }

  auto output = input->Sub(mean)->Mul(variance->Add(eps_)->Rsqrt());
  if (affine_) {
    output =
        output
            ->Mul(parameters_[kParamWeightName]->View({1, num_features_, 1, 1}))
            ->Add(parameters_[kParamBiasName]->View({1, num_features_, 1, 1}));
  }
  return {output};
}
}  // namespace infini_train::nn
