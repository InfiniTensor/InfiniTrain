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

BatchNorm2d::BatchNorm2d(int64_t num_features, double eps, float momentum,
                         Device device)
    : CloneableModule(kType), eps_(eps), momentum_(momentum) {
  CHECK_GT(num_features, 0);
  device_ = device;

  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();

  // Running statistics are buffers: they live in StateDict and follow To(),
  // but are never handed to an Optimizer.
  RegisterBuffer(kRunningMeanName,
                 std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                                          DataType::kFLOAT32, device_));
  RegisterBuffer(kRunningVarName,
                 std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                                          DataType::kFLOAT32, device_));
  ResetParameters();
}

void BatchNorm2d::ResetParameters() {
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);
  buffers_[kRunningMeanName]->Fill(0.0f);
  buffers_[kRunningVarName]->Fill(1.0f);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto outputs =
      std::make_shared<autograd::BatchNorm>(eps_, momentum_, IsTraining())
          ->Apply({input_tensors[0], parameters_[kParamWeightName],
                   parameters_[kParamBiasName], buffers_[kRunningMeanName],
                   buffers_[kRunningVarName]});
  return {outputs[0]};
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
}  // namespace infini_train::nn
