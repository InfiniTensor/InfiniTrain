#include "infini_train/include/nn/modules/normalization.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#ifdef USE_CUDNN_VISION
#include "infini_train/include/nn/vision_utils.h"
#endif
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

BatchNorm2d::BatchNorm2d(int64_t num_features, double eps, float momentum,
                         bool affine, bool track_running_stats, Device device,
                         int fused_activation)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum),
      affine_(affine),
      track_running_stats_(track_running_stats),
      fused_activation_(fused_activation) {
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
    buffers_[kBufferRunningMeanName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferRunningVarName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferNumBatchesTrackedName] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device_);
  }
  ResetParameters();
}

void BatchNorm2d::ResetRunningStats() {
  if (!track_running_stats_) {
    return;
  }
  init::Zeros(buffers_[kBufferRunningMeanName]);
  init::Ones(buffers_[kBufferRunningVarName]);
  buffers_[kBufferNumBatchesTrackedName]->Fill(static_cast<int64_t>(0));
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
  CHECK_EQ(input_tensors.size(), 1U) << "BatchNorm2d expects exactly 1 input";
  std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  std::shared_ptr<Tensor> num_batches_tracked =
      track_running_stats_ ? buffers_[kBufferNumBatchesTrackedName] : nullptr;

  static const bool allow_fused_act = []() {
    const char *env = std::getenv("INFINI_FUSE_BN_ACT");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
         std::strcmp(env, "OFF") == 0)) {
      return false;
    }
    return true;
  }();

  bool fuse = allow_fused_act;
#ifdef USE_CUDNN_VISION
  // Use the actual cuDNN output for the activation's backward mask in
  // deterministic alignment mode; fast/off modes retain fused BN+Act.
  if (vision::GetCudnnVisionMode() == vision::CudnnVisionMode::kDeterministic &&
      device_.IsCUDA() && is_training() && affine_ && track_running_stats_ &&
      input_tensors[0]->Dtype() == DataType::kFLOAT32) {
    fuse = false;
  }
#endif
  const int active_fused = fuse ? fused_activation_ : kActivationNone;
  auto fn = std::make_shared<autograd::BatchNorm2d>(
      running_mean, running_var, num_batches_tracked, is_training(),
      track_running_stats_, momentum_, eps_, active_fused);
  auto outputs =
      affine_ ? fn->Apply({input_tensors[0], parameters_[kParamWeightName],
                           parameters_[kParamBiasName]})
              : fn->Apply({input_tensors[0]});
  auto out = outputs[0];
  if (fused_activation_ != kActivationNone && !fuse) {
    if (fused_activation_ == kActivationReLU) {
      out = std::make_shared<autograd::ReLU>()->Apply({out})[0];
    } else if (fused_activation_ == kActivationReLU6) {
      out = std::make_shared<autograd::ReLU6>()->Apply({out})[0];
    }
  }
  return {out};
}
}  // namespace infini_train::nn
