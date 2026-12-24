#include "infini_train/include/nn/modules/batch_norm2d.h"

#include <cmath>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {

using BatchNormResult =
    std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
               std::shared_ptr<Tensor>>;

class BatchNorm2dFunction : public autograd::Function {
 public:
  BatchNorm2dFunction(float eps, float momentum, bool training)
      : Function("BatchNorm2d"),
        eps_(eps),
        momentum_(momentum),
        training_(training) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto [output, mean, rstd] = Dispatcher::Instance().Call<BatchNormResult>(
        {inputs[0]->GetDevice().type(), "BatchNorm2dForward"}, inputs[0],
        inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], eps_, momentum_,
        training_);
    return {output, mean, rstd};
  }

  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override {
    // mean and rstd are new tensors in both modes, never aliases of the running
    // buffers; later training or LoadStateDict must not change this backward.
    ctx_.MarkNonDifferentiable({outputs[1], outputs[2]});
    ctx_.SaveForBackward({inputs[0], inputs[1], outputs[1], outputs[2]});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    const auto saved = ctx_.GetSavedTensors();
    CHECK_EQ(saved.size(), 4);
    CHECK_GE(grad_outputs.size(), 1);
    CHECK(grad_outputs[0]);
    CHECK(grad_outputs[0]->Dtype() == DataType::kFLOAT32);
    CHECK(grad_outputs[0]->GetDevice() == saved[0]->GetDevice());
    CHECK(grad_outputs[0]->Dims() == saved[0]->Dims());
    auto [dx, dweight, dbias] = Dispatcher::Instance().Call<BatchNormResult>(
        {saved[0]->GetDevice().type(), "BatchNorm2dBackward"}, saved[0],
        saved[1], saved[2], saved[3], grad_outputs[0], training_);
    return {dx, dweight, dbias, nullptr, nullptr, nullptr};
  }

 private:
  float eps_;
  float momentum_;
  bool training_;
};

void CheckVectorState(const std::shared_ptr<Tensor> &tensor, int64_t channels,
                      Device device, bool buffer) {
  CHECK(tensor);
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  CHECK(tensor->GetDevice() == device);
  CHECK(tensor->Dims() == std::vector<int64_t>{channels});
  if (buffer) {
    CHECK(!tensor->requires_grad());
  }
}

}  // namespace

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum) {
  CHECK_GT(num_features, 0);
  CHECK(std::isfinite(eps) && eps >= 0.0f);
  CHECK(std::isfinite(momentum));
  device_ = device;
  const std::vector<int64_t> shape{num_features};
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
  buffers_[kRunningMeanName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  buffers_[kRunningVarName] =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  buffers_[kNumBatchesTrackedName] = std::make_shared<Tensor>(
      std::vector<int64_t>{}, DataType::kINT64, device);
  parameters_[kParamWeightName]->Fill(1.0f);
  parameters_[kParamBiasName]->Fill(0.0f);
  buffers_[kRunningMeanName]->Fill(0.0f);
  buffers_[kRunningVarName]->Fill(1.0f);
  buffers_[kNumBatchesTrackedName]->Fill(0);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK(input);
  CHECK(input->Dtype() == DataType::kFLOAT32) << "BatchNorm2d requires FP32";
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects NCHW";
  CHECK_GT(dims[0], 0);
  CHECK_EQ(dims[1], num_features_);
  CHECK_GT(dims[2], 0);
  CHECK_GT(dims[3], 0);
  if (training()) {
    // Compare without multiplying dimensions, avoiding a signed overflow.
    CHECK(dims[0] > 1 || dims[2] > 1 || dims[3] > 1)
        << "BatchNorm2d training requires more than one value per channel";
  }
  const auto device = input->GetDevice();
  CHECK(device == device_);
  const auto &weight = parameters_.at(kParamWeightName);
  const auto &bias = parameters_.at(kParamBiasName);
  const auto &mean = buffers_.at(kRunningMeanName);
  const auto &var = buffers_.at(kRunningVarName);
  const auto &count = buffers_.at(kNumBatchesTrackedName);
  CheckVectorState(weight, num_features_, device, false);
  CheckVectorState(bias, num_features_, device, false);
  CheckVectorState(mean, num_features_, device, true);
  CheckVectorState(var, num_features_, device, true);
  CHECK(count);
  CHECK(count->Dtype() == DataType::kINT64);
  CHECK(count->Dims().empty());
  CHECK(count->GetDevice() == device);
  CHECK(!count->requires_grad());

  auto result =
      std::make_shared<BatchNorm2dFunction>(eps_, momentum_, training())
          ->Apply({input, weight, bias, mean, var, count});
  return {result[0]};
}

void BatchNorm2d::To(DataType dtype) {
  for (auto &[name, parameter] : parameters_) {
    parameter = std::make_shared<Tensor>(parameter->To(dtype));
  }
  for (auto &[name, buffer] : buffers_) {
    if (name != kNumBatchesTrackedName) {
      buffer = std::make_shared<Tensor>(buffer->To(dtype));
    }
  }
}

}  // namespace infini_train::nn
