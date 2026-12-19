#include "infini_train/include/nn/modules/batchnorm2d.h"

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autograd/batchnorm2d.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device)
    : CloneableModule(kType), num_features_(num_features), eps_(eps),
      momentum_(momentum) {
  device_ = device;
  CHECK_GT(num_features, 0);

  // Parameters (learnable, updated by Optimizer)
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();

  // Buffers (not learnable, NOT updated by Optimizer)
  // running_mean initialized to 0, running_var initialized to 1
  // (matches torch.nn.BatchNorm2d defaults).
  buffers_[kBufferRunningMeanName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_);
  buffers_[kBufferRunningMeanName]->Fill(0.0f);

  buffers_[kBufferRunningVarName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features},
                               DataType::kFLOAT32, device_);
  buffers_[kBufferRunningVarName]->Fill(1.0f);

  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(!input_tensors.empty());
  // training_ is inherited from the Module base class (see
  // module_train_eval_patch.md).  When the base class train()/eval() patch
  // is applied, this read picks up the correct mode.
  auto outs = std::make_shared<autograd::BatchNorm2d>(eps_, momentum_,
                                                       training_)
                  ->Apply(std::vector<std::shared_ptr<Tensor>>{
                      input_tensors[0],
                      parameters_[kParamWeightName],
                      parameters_[kParamBiasName],
                      buffers_[kBufferRunningMeanName],
                      buffers_[kBufferRunningVarName],
                  });
  // outs = {output, [mean, rstd]} -- return only the output tensor.
  return {outs[0]};
}

void BatchNorm2d::ResetParameters() {
  // weight initialized to 1, bias initialized to 0
  // (matches torch.nn.BatchNorm2d defaults).
  parameters_[kParamWeightName]->Fill(1.0f);
  parameters_[kParamBiasName]->Fill(0.0f);
}

}  // namespace infini_train::nn
