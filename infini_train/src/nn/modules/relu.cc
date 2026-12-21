#include "infini_train/include/nn/modules/relu.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto x = inputs[0];
  CHECK(x->Dtype() == DataType::kFLOAT32);
  auto mask = x->Detach()->Le(0);
  return {x->MaskedFill(std::make_shared<Tensor>(mask->To(x->Dtype())), 0)};
}

namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

class ReLU6Function : public autograd::Function {
 public:
  ReLU6Function() : Function("ReLU6Function") {}

  Tensors Forward(const Tensors &inputs) override {
    const auto &x = inputs.at(0);
    const auto device = x->GetDevice();
    auto y = std::make_shared<Tensor>(x->Dims(), x->Dtype(), device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "ReLU6Forward"}, static_cast<int64_t>(y->NumElements()),
        static_cast<const float *>(x->DataPtr()),
        static_cast<float *>(y->DataPtr()), device);
    return {y};
  }

  void SetupContext(const Tensors &, const Tensors &outputs) override {
    ctx_.SaveForBackward(outputs);
  }

  Tensors Backward(const Tensors &gradients) override {
    const auto y = ctx_.GetSavedTensors().at(0);
    const auto &dy = gradients.at(0);
    const auto device = dy->GetDevice();
    auto dx = std::make_shared<Tensor>(dy->Dims(), dy->Dtype(), device);
    Dispatcher::Instance().Call<void>({device.type(), "ReLU6Backward"},
                                      static_cast<int64_t>(dx->NumElements()),
                                      static_cast<const float *>(y->DataPtr()),
                                      static_cast<const float *>(dy->DataPtr()),
                                      static_cast<float *>(dx->DataPtr()),
                                      device);
    return {dx};
  }
};
}  // namespace

Tensors ReLU6::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  CHECK(inputs[0]->Dtype() == DataType::kFLOAT32);
  return std::make_shared<ReLU6Function>()->Apply(inputs);
}
}  // namespace infini_train::nn
