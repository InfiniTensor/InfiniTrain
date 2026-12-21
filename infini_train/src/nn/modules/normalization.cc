#include "infini_train/include/nn/modules/normalization.h"

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/view_geometry.h"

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
  const auto &input = x[0];
  const auto &weight = parameters_[kParamWeightName];
  const auto device = input->GetDevice();
  const auto &registry = Dispatcher::Instance();
  const auto &dims = input->Dims();
  const auto supports = [&](const Dispatcher::LookupKey &key) {
    return registry.HasKernel(key) &&
           registry.GetKernel(key).Capabilities().SupportsDtype(input->Dtype());
  };
  if ((input->Dtype() == DataType::kFLOAT32 ||
       input->Dtype() == DataType::kBFLOAT16) &&
      weight->Dtype() == input->Dtype() && !dims.empty() &&
      input->NumElements() && weight->Dims().size() == 1 &&
      weight->Dims()[0] == dims.back() && !LayoutConfig::Forced() &&
      !LayoutConfig::LegacyViews() && LayoutConfig::FusedRMSNorm() &&
      supports({device.type(), "RMSNormForward"}) &&
      supports({device.type(), "RMSNormBackward"})) {
    auto fused = [&](const std::shared_ptr<Tensor> &rows) {
      return std::make_shared<autograd::RMSNorm>(eps_)->Apply(
          {rows, weight})[0];
    };
    if (dims.size() == 3) {
      return {fused(input)};
    }
    // Preserve the kernel's [batch, token, channel] contract. In particular
    // [B,T,H,D] split from QKV becomes [B*T,H,D] with a gap between tokens.
    const auto tokens = dims.size() == 1 ? 1 : dims[dims.size() - 2];
    const auto batches =
        static_cast<int64_t>(input->NumElements()) / dims.back() / tokens;
    const std::vector<int64_t> shape{batches, tokens, dims.back()};
    if (layout::ViewStrides(dims, input->Strides(), shape)) {
      return {fused(input->View(shape))->View(dims)};
    }
  }
  auto norm =
      input *
      function::Rsqrt(function::Mean(function::Pow(input, 2), -1, true) + eps_);
  return {norm * weight};
}
}  // namespace infini_train::nn
