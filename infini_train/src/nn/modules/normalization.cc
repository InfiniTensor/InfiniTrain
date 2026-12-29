#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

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

RMSNorm::RMSNorm(int64_t dim, float eps, Device device, bool use_fused_cuda)
    : CloneableModule(kType), eps_(eps), use_fused_cuda_(use_fused_cuda) {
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
  const auto device = x.at(0)->GetDevice().type();
  if ((device == Device::DeviceType::kCUDA && !use_fused_cuda_) ||
      (device == Device::DeviceType::kPrivateUse1 &&
       (!Dispatcher::Instance().HasKernel({device, "RMSNormForward"}) ||
        !Dispatcher::Instance().HasKernel({device, "RMSNormBackward"})))) {
    auto norm =
        x[0] * function::Rsqrt(
                   function::Mean(function::Pow(x[0], 2), -1, true) + eps_);
    return {norm * parameters_[kParamWeightName]};
  }
  auto outputs = std::make_shared<autograd::RMSNorm>(eps_)->Apply(
      {x[0], parameters_[kParamWeightName]});
  return {outputs[0]};
}
}  // namespace infini_train::nn
