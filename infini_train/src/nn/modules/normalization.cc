#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autocast.h"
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

std::shared_ptr<Tensor> LayerNorm::ForwardWithDtype(
    const std::shared_ptr<Tensor> &input, std::optional<DataType> out_dtype) {
  auto outputs = std::make_shared<autograd::LayerNorm>(eps_, out_dtype)
                     ->Apply({input, parameters_[kParamWeightName],
                              parameters_[kParamBiasName]});
  return outputs[0];
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return {ForwardWithDtype(input_tensors[0], std::nullopt)};
}

void LayerNorm::ResetParameters() {
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);
}

float LayerNorm::eps() const { return eps_; }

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

std::shared_ptr<Tensor> RMSNorm::ForwardWithDtype(
    const std::shared_ptr<Tensor> &input, std::optional<DataType> out_dtype) {
  const auto &weight = parameters_[kParamWeightName];
  const auto device = input->GetDevice().type();
  const auto is_supported_fp = [](DataType dtype) {
    return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
           dtype == DataType::kFLOAT16;
  };
  // Under active autocast, the composite path promotes via Pow/Rsqrt to FP32.
  // Only take the fused path when the output dtype matches (i.e. at least one
  // operand is already FP32, autocast is disabled, or caller explicitly
  // specifies out_dtype) and the backend registers both RMSNorm kernels.
  const bool autocast_parity_ok = out_dtype.has_value() ||
                                  input->Dtype() == DataType::kFLOAT32 ||
                                  weight->Dtype() == DataType::kFLOAT32 ||
                                  !GetCurrentAutocastContext().enabled;
  if (input->GetDevice() == weight->GetDevice() && !input->Dims().empty() &&
      weight->Dims().size() == 1 && input->Dims().back() == weight->Dims()[0] &&
      is_supported_fp(input->Dtype()) && is_supported_fp(weight->Dtype()) &&
      autocast_parity_ok &&
      Dispatcher::Instance().HasKernel({device, "RMSNormForward"}) &&
      Dispatcher::Instance().HasKernel({device, "RMSNormBackward"})) {
    auto outputs = std::make_shared<autograd::RMSNorm>(eps_, out_dtype)
                       ->Apply({input, weight});
    return outputs[0];
  }
  // broadcasted Mul([4, 64, 2048] * [4, 64, 1])
  auto norm =
      input *
      function::Rsqrt(function::Mean(function::Pow(input, 2), -1, true) + eps_);
  return norm * weight;
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return {ForwardWithDtype(x[0], std::nullopt)};
}

float RMSNorm::eps() const { return eps_; }
}  // namespace infini_train::nn
