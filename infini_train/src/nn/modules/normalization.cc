#include "infini_train/include/nn/modules/normalization.h"

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autocast.h"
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
  device_ = device;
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
  const auto &input = x.at(0);
  const auto &weight = parameters_.at(kParamWeightName);
  if (input->Dims().empty() || !input->Dims().back() ||
      weight->Dims().size() != 1 || weight->Dims()[0] != input->Dims().back() ||
      input->GetDevice() != weight->GetDevice())
    throw std::invalid_argument("RMSNorm expects one weight per feature");
  for (auto dtype : {input->Dtype(), weight->Dtype()}) {
    if (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16 &&
        dtype != DataType::kFLOAT16)
      throw std::invalid_argument("unsupported RMSNorm dtype");
  }

  // Cast before squaring and share the FP32 edge between both branches.
  // Their gradients must meet before rounding back to the input dtype.
  const auto value = input->Cast(DataType::kFLOAT32);
  const auto ms = function::Mean(function::Pow(value, 2), -1, true);
  const auto norm = value * function::Rsqrt(ms + eps_);
  const auto output = norm * weight->Cast(DataType::kFLOAT32);
  const auto dtype = GetCurrentAutocastContext().enabled
                         ? DataType::kFLOAT32
                         : PromoteDataTypes(input->Dtype(), weight->Dtype());
  return {output->Cast(dtype)};
}
}  // namespace infini_train::nn
