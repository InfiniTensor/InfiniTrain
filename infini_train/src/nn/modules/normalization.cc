#include "infini_train/include/nn/modules/normalization.h"

#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
class StridedRMSNorm final : public autograd::Function {
 public:
  explicit StridedRMSNorm(float eps)
      : Function("StridedRMSNormFunction"), eps_(eps) {}
  Tensors Forward(const Tensors &inputs) override {
    const auto &x = inputs.at(0), &w = inputs.at(1);
    auto dev = x->GetDevice();
    const auto &dims = x->Dims();
    auto y = std::make_shared<Tensor>(dims, DataType::kFLOAT32, dev);
    auto mean_eps = std::make_shared<Tensor>(
        std::vector<int64_t>{dims[0], dims[1]}, DataType::kFLOAT32, dev);
    Dispatcher::Instance().Call<void>({dev.type(), "RMSNormViewForward"}, dev,
                                      dims.data(), x->Strides().data(),
                                      w->Strides().back(), eps_,
                                      static_cast<const void *>(x->DataPtr()),
                                      static_cast<const void *>(w->DataPtr()),
                                      y->DataPtr(), mean_eps->DataPtr());
    return {y, mean_eps};
  }
  void SetupContext(const Tensors &in, const Tensors &out) override {
    ctx_.MarkNonDifferentiable({out[1]});
    ctx_.SaveForBackward({in[0], in[1], out[1]});
  }
  Tensors Backward(const Tensors &grads) override {
    const auto saved = ctx_.GetSavedTensors();
    const auto &x = saved.at(0), &w = saved.at(1), &mean_eps = saved.at(2);
    auto dev = x->GetDevice();
    auto dy = grads.at(0);
    if (dy->Dtype() != DataType::kFLOAT32)
      dy = std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
    const auto &need = ctx_.needs_input_grad();
    auto dx = need[0]
                  ? std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, dev)
                  : nullptr;
    auto dw = need[1]
                  ? std::make_shared<Tensor>(w->Dims(), DataType::kFLOAT32, dev)
                  : nullptr;
    auto dscale =
        need[2] ? std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, dev)
                : nullptr;
    Dispatcher::Instance().Call<void>(
        {dev.type(), "RMSNormViewSplitBackward"}, dev, x->Dims().data(),
        x->Strides().data(), dy->Strides().data(), w->Strides().back(),
        static_cast<const void *>(x->DataPtr()),
        static_cast<const void *>(w->DataPtr()),
        static_cast<const void *>(mean_eps->DataPtr()),
        static_cast<const void *>(dy->DataPtr()), dx ? dx->DataPtr() : nullptr,
        dw ? dw->DataPtr() : nullptr, dscale ? dscale->DataPtr() : nullptr);
    return {dx, dw, dscale};
  }

 private:
  float eps_;
};
}  // namespace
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
  const auto &w = parameters_[kParamWeightName];
  if (input->Dims().size() == 3 && input->NumElements() &&
      w->Dims() == std::vector<int64_t>{input->Dims().back()} &&
      input->Dtype() == DataType::kFLOAT32 &&
      w->Dtype() == DataType::kFLOAT32 &&
      input->GetDevice() == w->GetDevice() && !layout::LegacyViews() &&
      Dispatcher::Instance().HasKernel(
          {input->GetDevice().type(), "RMSNormViewForward"}) &&
      Dispatcher::Instance().HasKernel(
          {input->GetDevice().type(), "RMSNormViewSplitBackward"})) {
    layout::Report("RMSNorm", *input, "direct strided input");
    // The direct multiplier and the mean-square each consume x. Preserve
    // both edges so that an existing residual is accumulated in graph order.
    return {
        std::make_shared<StridedRMSNorm>(eps_)->Apply({input, w, input})[0]};
  }
  // broadcasted Mul([4, 64, 2048] * [4, 64, 1])
  auto norm =
      x[0] *
      function::Rsqrt(function::Mean(function::Pow(x[0], 2), -1, true) + eps_);
  return {norm * parameters_[kParamWeightName]};
}
}  // namespace infini_train::nn
