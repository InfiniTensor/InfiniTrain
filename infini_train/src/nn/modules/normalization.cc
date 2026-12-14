#include "infini_train/include/nn/modules/normalization.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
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

class BatchNormTraining final : public autograd::Function {
 public:
  BatchNormTraining(float eps, float momentum, bool fused)
      : Function(fused ? "BatchNormFused" : "BatchNormCudnn"),
        fused_(fused),
        eps_(eps),
        momentum_(momentum) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto output =
        Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
            {inputs[0]->GetDevice().type(),
             fused_ ? "BatchNormFusedTraining" : "BatchNormCudnnTraining"},
            inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], eps_,
            momentum_);
    ctx_.SaveForBackward({inputs[0], inputs[1], output[1], output[2]});
    return {output[0]};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    const auto saved = ctx_.GetSavedTensors();
    auto grads =
        Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
            {saved[0]->GetDevice().type(),
             fused_ ? "BatchNormFusedBackward" : "BatchNormCudnnBackward"},
            saved[0], saved[1], saved[2], saved[3],
            grad_outputs[0]->Contiguous(), eps_);
    grads.resize(5);
    return grads;
  }

 private:
  bool fused_;
  float eps_;
  float momentum_;
};

#ifdef USE_CUDA
class BatchNormChannelMean final : public autograd::Function {
 public:
  explicit BatchNormChannelMean(std::vector<int64_t> dims)
      : Function("BatchNormChannelMean"), dims_(std::move(dims)) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {inputs[0]->GetDevice().type(), "BatchNormChannelMean"}, inputs[0])};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {grad_outputs[0]->GetDevice().type(), "BatchNormChannelMeanBackward"},
        grad_outputs[0], dims_)};
  }

 private:
  std::vector<int64_t> dims_;
};
#endif

std::shared_ptr<Tensor> ChannelMean(const std::shared_ptr<Tensor> &tensor) {
#ifdef USE_CUDA
  const auto *setting = std::getenv("INFINI_TRAIN_CUDA_BATCHNORM_CHANNEL_MEAN");
  if (tensor->GetDevice().IsCUDA() && setting && setting[0] == '1' &&
      setting[1] == '\0') {
    return std::make_shared<BatchNormChannelMean>(tensor->Dims())
        ->Apply({tensor})[0];
  }
#endif
  return tensor->Mean(3, true)->Mean(2, true)->Mean(0, true);
}

}  // namespace

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum) {
  CHECK_GT(num_features_, 0);
  CHECK(std::isfinite(eps_) && eps_ >= 0.0f);
  CHECK_GE(momentum_, 0.0f);
  CHECK_LE(momentum_, 1.0f);
  device_ = device;

  const std::vector<int64_t> dims{num_features_};
  auto weight = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device_);
  auto bias = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device_);
  auto running_mean =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, device_);
  auto running_var =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, device_);
  init::Ones(weight);
  init::Zeros(bias);
  init::Zeros(running_mean);
  init::Ones(running_var);

  parameters_[kParamWeightName] = weight->RequiresGrad();
  parameters_[kParamBiasName] = bias->RequiresGrad();
  buffers_[kRunningMeanName] = running_mean;
  buffers_[kRunningVarName] = running_var;
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CHECK(input != nullptr);
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(input->GetDevice() == device_);
  CHECK(input->IsContiguous());
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK_EQ(dims[1], num_features_);
  CHECK_GT(dims[0], 0);
  CHECK_GT(dims[2], 0);
  CHECK_GT(dims[3], 0);

  const std::vector<int64_t> channel_shape{1, num_features_, 1, 1};
  const auto &running_mean = buffers_.at(kRunningMeanName);
  const auto &running_var = buffers_.at(kRunningVarName);
  std::shared_ptr<Tensor> centered;
  std::shared_ptr<Tensor> variance;
  if (IsTraining()) {
    const auto count = input->NumElements() / num_features_;
    CHECK_GT(count, 1) << "BatchNorm2d training needs two values per channel";
    const auto *cpu = std::getenv("INFINI_TRAIN_CPU_BATCHNORM_FUSED");
    if (cpu && cpu[0] == '1' && cpu[1] == '\0' &&
        device_.type() == Device::DeviceType::kCPU && eps_ > 0) {
      return std::make_shared<BatchNormTraining>(eps_, momentum_, true)
          ->Apply({input, parameters_.at(kParamWeightName),
                   parameters_.at(kParamBiasName), running_mean, running_var});
    }
#ifdef USE_CUDA
    const auto *cudnn = std::getenv("INFINI_TRAIN_CUDA_BATCHNORM_CUDNN");
    if (cudnn && cudnn[0] == '1' && cudnn[1] == '\0' &&
        input->GetDevice().IsCUDA() && eps_ >= 1e-5f &&
        Dispatcher::Instance().HasKernel(
            {input->GetDevice().type(), "BatchNormCudnnTraining"})) {
      return std::make_shared<BatchNormTraining>(eps_, momentum_, false)
          ->Apply({input, parameters_.at(kParamWeightName),
                   parameters_.at(kParamBiasName), running_mean, running_var});
    }
    const auto *fused = std::getenv("INFINI_TRAIN_CUDA_BATCHNORM_FUSED");
    if (fused && fused[0] == '1' && fused[1] == '\0' &&
        input->GetDevice().IsCUDA() && eps_ > 0 &&
        input->NumElements() <= 2147483647) {
      return std::make_shared<BatchNormTraining>(eps_, momentum_, true)
          ->Apply({input, parameters_.at(kParamWeightName),
                   parameters_.at(kParamBiasName), running_mean, running_var});
    }
#endif
    auto mean = ChannelMean(input);
    centered = input->Sub(mean);
    variance = ChannelMean(centered->Mul(centered));

    // Use batch population variance in the graph, but update the buffer with
    // the sample variance. Buffer updates do not participate in autograd.
    autograd::NoGradGuard no_grad;
    const float correction =
        static_cast<float>(count) / static_cast<float>(count - 1);
    const auto mean_flat = mean->View({num_features_});
    const auto var_flat = variance->View({num_features_});
    running_mean->CopyFrom(
        running_mean->Mul(1.0f - momentum_)->Add(mean_flat->Mul(momentum_)));
    running_var->CopyFrom(running_var->Mul(1.0f - momentum_)
                              ->Add(var_flat->Mul(momentum_ * correction)));
  } else {
    centered = input->Sub(running_mean->View(channel_shape));
    variance = running_var->View(channel_shape);
  }

  auto normalized = centered->Mul(variance->Add(eps_)->Rsqrt());
  return {normalized->Mul(parameters_.at(kParamWeightName)->View(channel_shape))
              ->Add(parameters_.at(kParamBiasName)->View(channel_shape))};
}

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
}  // namespace infini_train::nn
