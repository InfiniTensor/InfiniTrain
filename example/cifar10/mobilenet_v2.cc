#include "example/cifar10/mobilenet_v2.h"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/modules/relu.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

class ConvBNReLU6 : public nn::CloneableModule<ConvBNReLU6> {
 public:
  ConvBNReLU6(int in, int out, int kernel, int stride, int groups,
              Device device)
      : CloneableModule("ConvBNReLU6") {
    device_ = device;
    modules_["0"] = std::make_shared<nn::Conv2d>(
        in, out, kernel, stride, kernel / 2, groups, false, device);
    modules_["1"] = std::make_shared<nn::BatchNorm2d>(out, 1e-5, 0.1f, device);
    modules_["2"] = std::make_shared<nn::ReLU6>();
  }

  Tensors Forward(const Tensors &inputs) override {
    auto x = (*modules_.at("0"))(inputs);
    x = (*modules_.at("1"))(x);
    return (*modules_.at("2"))(x);
  }
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int in, int out, int expand, int stride, Device device)
      : CloneableModule("InvertedResidual"),
        expand_(expand != 1),
        residual_(stride == 1 && in == out) {
    device_ = device;
    const int hidden = in * expand;
    int index = 0;
    const auto key = [&index]() { return "conv." + std::to_string(index++); };
    if (expand_) {
      modules_[key()] =
          std::make_shared<ConvBNReLU6>(in, hidden, 1, 1, 1, device);
    }
    modules_[key()] = std::make_shared<ConvBNReLU6>(hidden, hidden, 3, stride,
                                                    hidden, device);
    modules_[key()] =
        std::make_shared<nn::Conv2d>(hidden, out, 1, 1, 0, 1, false, device);
    modules_[key()] =
        std::make_shared<nn::BatchNorm2d>(out, 1e-5, 0.1f, device);
  }

  Tensors Forward(const Tensors &inputs) override {
    auto x = inputs;
    for (int index = 0; index < (expand_ ? 4 : 3); ++index)
      x = (*modules_.at("conv." + std::to_string(index)))(x);
    if (residual_) {
      CHECK(x[0]->Dims() == inputs.at(0)->Dims());
      x[0] = inputs[0]->Add(x[0]);
    }
    return x;
  }

 private:
  bool expand_;
  bool residual_;
};

struct Stage {
  int expand, channels, repeats, stride;
};
constexpr std::array<Stage, 7> kStages{{
    {1, 16, 1, 1},
    {6, 24, 2, 1},
    {6, 32, 3, 2},
    {6, 64, 4, 2},
    {6, 96, 3, 1},
    {6, 160, 3, 2},
    {6, 320, 1, 1},
}};
}  // namespace

MobileNetV2::MobileNetV2(Device device) : CloneableModule("MobileNetV2") {
  device_ = device;
  const auto feature = [this]() {
    return "features." + std::to_string(feature_count_++);
  };
  modules_[feature()] = std::make_shared<ConvBNReLU6>(3, 32, 3, 1, 1, device);
  int in = 32;
  for (const auto &stage : kStages) {
    for (int repeat = 0; repeat < stage.repeats; ++repeat) {
      const int stride = repeat == 0 ? stage.stride : 1;
      modules_[feature()] = std::make_shared<InvertedResidual>(
          in, stage.channels, stage.expand, stride, device);
      in = stage.channels;
    }
  }
  modules_[feature()] =
      std::make_shared<ConvBNReLU6>(in, 1280, 1, 1, 1, device);
  modules_["pool"] = std::make_shared<nn::AdaptiveAvgPool2d>();
  modules_["classifier.1"] =
      std::make_shared<nn::Linear>(1280, 10, true, device);
}

std::vector<MobileNetV2::Ptr> MobileNetV2::Forward(
    const std::vector<Ptr> &inputs) {
  return {ForwardObserved(inputs.at(0), {})};
}

MobileNetV2::Ptr MobileNetV2::ForwardObserved(const Ptr &input,
                                              const Observer &observe) {
  Tensors x{input};
  for (int index = 0; index < feature_count_; ++index) {
    const auto name = "features." + std::to_string(index);
    x = (*modules_.at(name))(x);
    if (observe) observe(name, x[0]);
  }
  x = (*modules_.at("pool"))(x);
  const auto &dims = x[0]->Dims();
  auto pooled = x[0]->View({dims[0], dims[1]});
  if (observe) observe("pool", pooled);
  return (*modules_.at("classifier.1"))({pooled})[0];
}
}  // namespace infini_train::cifar10
