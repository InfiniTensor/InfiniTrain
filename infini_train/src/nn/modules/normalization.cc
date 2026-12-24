#include "infini_train/include/nn/modules/normalization.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
class DenseRMSNormalize : public autograd::Function {
 public:
  explicit DenseRMSNormalize(float eps)
      : Function("DenseRMSNormalizeFunction"), eps_(eps) {}
  std::vector<TensorPtr> Forward(
      const std::vector<TensorPtr> &inputs) override {
    return Dispatcher::Instance().Call<std::vector<TensorPtr>>(
        {inputs[0]->GetDevice().type(), "WeightedRMSNormalizeDenseForward"},
        inputs[0], inputs[1], eps_);
  }
  void SetupContext(const std::vector<TensorPtr> &inputs,
                    const std::vector<TensorPtr> &outputs) override {
    ctx_.MarkNonDifferentiable({outputs[1], outputs[2]});
    ctx_.SaveForBackward({inputs[0], inputs[1], outputs[1], outputs[2]});
  }
  std::vector<TensorPtr> Backward(
      const std::vector<TensorPtr> &grads) override {
    const auto saved = ctx_.GetSavedTensors();
    TensorPtr residual;
    if (ctx_.needs_input_grad()[0] &&
        !std::getenv("INFINITRAIN_DISABLE_RESIDUAL_GRAD"))
      residual = TakePendingAddGradient(*saved[0]);
    return Dispatcher::Instance().Call<std::vector<TensorPtr>>(
        {saved[0]->GetDevice().type(), "WeightedRMSNormalizeDenseBackward"},
        saved[0], saved[1], saved[2], saved[3], grads[0],
        static_cast<bool>(ctx_.needs_input_grad()[0]),
        static_cast<bool>(ctx_.needs_input_grad()[1]), residual);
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
  const auto &x = input_tensors.at(0);
  auto weight = parameters_[kParamWeightName];
  auto bias = parameters_[kParamBiasName];
  const auto &shape = x->Dims();
  const auto &normalized_shape = weight->Dims();
  CHECK(!normalized_shape.empty() && shape.size() >= normalized_shape.size());
  CHECK(std::equal(normalized_shape.rbegin(), normalized_shape.rend(),
                   shape.rbegin()));
  auto fn = std::make_shared<autograd::LayerNorm>(eps_);
  if (shape.size() == 3 && normalized_shape.size() == 1)
    return {fn->Apply({x, weight, bias})[0]};
  const int64_t width = weight->NumElements();
  CHECK_GT(width, 0);
  const int64_t rows = x->NumElements() / width;
  auto flat = fn->Apply({x->Reshape({1, rows, width}), weight->Reshape({width}),
                         bias->Reshape({width})})[0];
  return {flat->Reshape(shape)};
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
  const auto &input = x.at(0);
  const auto &weight = parameters_[kParamWeightName];
  if (!GetCurrentAutocastContext().enabled &&
      (input->Dtype() == DataType::kBFLOAT16 ||
       input->Dtype() == DataType::kFLOAT16)) {
    if (input->Dtype() == DataType::kBFLOAT16 && !input->Dims().empty() &&
        input->Dims().size() <= 8 && input->NumElements() > 0 &&
        Dispatcher::Instance().HasKernel(
            {input->GetDevice().type(), "RMSNormalizeHeadsForward"})) {
      auto normalized =
          std::make_shared<autograd::RMSNormalizeHeads>(eps_)->Apply(
              {input})[0];
      auto rounded = std::make_shared<Tensor>(normalized->To(input->Dtype()));
      return {rounded->Mul(weight)};
    }
    auto fp = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    auto normalized = fp->Mul(fp->Pow(2)->Mean(-1, true)->Add(eps_)->Rsqrt());
    auto rounded = std::make_shared<Tensor>(normalized->To(input->Dtype()));
    return {rounded->Mul(weight)};
  }
  // Keep the existing dtype policy: under BF16 autocast the normalization
  // arithmetic is promoted to FP32, as in the composite Pow/Rsqrt path.
  if (input->GetDevice().IsCUDA() && GetCurrentAutocastContext().enabled &&
      input->IsContiguous() && input->Dtype() == DataType::kFLOAT32 &&
      weight->Dtype() == DataType::kFLOAT32 && !input->Dims().empty() &&
      input->NumElements() > 0 && weight->IsContiguous() &&
      weight->Dims().size() == 1 &&
      input->Dims().back() == weight->NumElements() &&
      weight->GetDevice() == input->GetDevice() &&
      input->NumElements() / input->Dims().back() <= 64LL * 65535) {
    // Save the residual and row statistics, without a full normalized copy.
    auto fn = std::make_shared<DenseRMSNormalize>(eps_);
    return {fn->Apply({input, weight})[0]};
  }
  if (!input->IsContiguous() && !input->Dims().empty() &&
      input->Dims().size() <= 8 && input->NumElements() > 0 &&
      weight->Dtype() == DataType::kFLOAT32 &&
      (input->Dtype() == DataType::kFLOAT32 ||
       (input->Dtype() == DataType::kBFLOAT16 &&
        GetCurrentAutocastContext().enabled)) &&
      Dispatcher::Instance().HasKernel(
          {input->GetDevice().type(), "RMSNormalizeHeadsForward"})) {
    auto normalized =
        std::make_shared<autograd::RMSNormalizeHeads>(eps_)->Apply({input})[0];
    return {normalized * weight};
  }
  // broadcasted Mul([4, 64, 2048] * [4, 64, 1])
  auto norm =
      x[0] *
      function::Rsqrt(function::Mean(function::Pow(x[0], 2), -1, true) + eps_);
  return {norm * parameters_[kParamWeightName]};
}
}  // namespace infini_train::nn
