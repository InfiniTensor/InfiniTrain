#include "infini_train/include/nn/modules/sync_batchnorm.h"
#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

#include "infini_train/include/autograd/sync_batchnorm.h"

namespace infini_train::nn {
namespace {
bool g_sync_bn_enabled = false;
}

void SetSyncBatchNormEnabled(bool enabled) { g_sync_bn_enabled = enabled; }
bool GetSyncBatchNormEnabled() { return g_sync_bn_enabled; }

std::shared_ptr<Module> MakeBatchNorm2d(int64_t num_features, float eps,
                                        float momentum, Device device) {
  if (g_sync_bn_enabled) {
    return std::make_shared<SyncBatchNorm2d>(num_features, eps, momentum,
                                             device);
  }
  return std::make_shared<BatchNorm2d>(num_features, eps, momentum, device);
}

SyncBatchNorm2d::SyncBatchNorm2d(int64_t num_features, float eps,
                                 float momentum, Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum) {
  device_ = device;
  const std::vector<int64_t> shape{num_features_};
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  buffers_[kBufferRunningMeanName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
  buffers_[kBufferRunningVarName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> SyncBatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  // The autograd node's type ("SyncBatchNorm2dFunction") is deliberately NOT
  // in the framework autocast policy map, so Apply() leaves inputs untouched.
  // The node's Forward() casts to FP32 itself (BN is an FP32 autocast op).
  auto outputs = std::make_shared<autograd::SyncBatchNorm2d>(
                     buffers_[kBufferRunningMeanName],
                     buffers_[kBufferRunningVarName], is_training(), momentum_,
                     eps_)
                     ->Apply({input_tensors[0], parameters_[kParamWeightName],
                              parameters_[kParamBiasName]});
  return {outputs[0]};
}

void SyncBatchNorm2d::ResetParameters() {
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);
  init::Zeros(buffers_[kBufferRunningMeanName]);
  init::Ones(buffers_[kBufferRunningVarName]);
}
}  // namespace infini_train::nn
