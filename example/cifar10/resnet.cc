#include "example/cifar10/resnet.h"

#include <stdint.h>

#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {

BasicBlock::BasicBlock(int64_t in_planes, int64_t planes, int64_t stride,
                       float bn_eps, float bn_momentum, Device device) {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(in_planes, planes, 3, stride,
                                                   1, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(
      planes, bn_eps, bn_momentum, true, true, device);
  modules_["relu1"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(planes, planes, 3, 1, 1, 1,
                                                   1, false, device);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(
      planes, bn_eps, bn_momentum, true, true, device);
  if (stride != 1 || in_planes != planes) {
    has_downsample_ = true;
    auto downsample = std::make_shared<nn::Sequential>();
    downsample->AddModule(
        "0", std::make_shared<nn::Conv2d>(in_planes, planes, 1, stride, 0, 1, 1,
                                          false, device));
    downsample->AddModule(
        "1", std::make_shared<nn::BatchNorm2d>(planes, bn_eps, bn_momentum,
                                               true, true, device));
    modules_["downsample"] = downsample;
  }
  modules_["relu2"] = std::make_shared<nn::ReLU>();
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto &x = input_tensors[0];
  std::shared_ptr<Tensor> identity = x;
  if (has_downsample_) {
    identity = (*modules_.at("downsample"))({x})[0];
  }
  auto out = (*modules_.at("conv1"))({x})[0];
  out = (*modules_.at("bn1"))({out})[0];
  out = (*modules_.at("relu1"))({out})[0];
  out = (*modules_.at("conv2"))({out})[0];
  out = (*modules_.at("bn2"))({out})[0];
  out = out + identity;
  out = (*modules_.at("relu2"))({out})[0];
  return {out};
}

ResNet18::ResNet18(int64_t num_classes, int64_t in_channels, int64_t base_width,
                   float bn_eps, float bn_momentum, Device device) {
  in_planes_ = base_width;
  modules_["conv1"] = std::make_shared<nn::Conv2d>(in_channels, base_width, 3,
                                                   1, 1, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(
      base_width, bn_eps, bn_momentum, true, true, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  modules_["layer1"] = MakeLayer(base_width, 2, 1, bn_eps, bn_momentum, device);
  modules_["layer2"] =
      MakeLayer(base_width * 2, 2, 2, bn_eps, bn_momentum, device);
  modules_["layer3"] =
      MakeLayer(base_width * 4, 2, 2, bn_eps, bn_momentum, device);
  modules_["layer4"] =
      MakeLayer(base_width * 8, 2, 2, bn_eps, bn_momentum, device);

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["fc"] =
      std::make_shared<nn::Linear>(base_width * 8, num_classes, true, device);

  ResetParameters();
}

std::shared_ptr<nn::Module> ResNet18::MakeLayer(int64_t planes,
                                                int64_t num_blocks,
                                                int64_t stride, float bn_eps,
                                                float bn_momentum,
                                                Device device) {
  auto seq = std::make_shared<nn::Sequential>();
  std::vector<int64_t> strides(num_blocks, 1);
  strides[0] = stride;
  for (int64_t i = 0; i < num_blocks; ++i) {
    seq->AddModule(std::to_string(i),
                   std::make_shared<BasicBlock>(in_planes_, planes, strides[i],
                                                bn_eps, bn_momentum, device));
    in_planes_ = planes;
  }
  return seq;
}

void ResNet18::ResetParameters() {
  // The root has no shared owner yet during construction.
  Apply([](nn::Module *m) {
    if (auto *conv = dynamic_cast<nn::Conv2d *>(m)) {
      if (conv->has_parameter("weight")) {
        nn::init::KaimingNormal(*conv->mutable_parameter("weight"), 0.0f,
                                nn::init::KaimingMode::kFanOut,
                                nn::init::NonLinearityType::kReLU);
      }
    } else if (auto *bn = dynamic_cast<nn::BatchNorm2d *>(m)) {
      bn->ResetRunningStats();
      if (bn->has_parameter("weight")) {
        nn::init::Ones(*bn->mutable_parameter("weight"));
      }
      if (bn->has_parameter("bias")) {
        nn::init::Zeros(*bn->mutable_parameter("bias"));
      }
    } else if (auto *linear = dynamic_cast<nn::Linear *>(m)) {
      if (linear->has_parameter("weight")) {
        int64_t in_features = (*linear->mutable_parameter("weight"))->Dims()[1];
        float bound = in_features > 0
                          ? (1.0f / std::sqrt(static_cast<float>(in_features)))
                          : 0.0f;
        nn::init::Uniform(*linear->mutable_parameter("weight"), -bound, bound);
      }
      if (linear->has_parameter("bias")) {
        int64_t in_features = (*linear->mutable_parameter("weight"))->Dims()[1];
        float bound = in_features > 0
                          ? (1.0f / std::sqrt(static_cast<float>(in_features)))
                          : 0.0f;
        nn::init::Uniform(*linear->mutable_parameter("bias"), -bound, bound);
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*modules_.at("conv1"))(input_tensors)[0];
  out = (*modules_.at("bn1"))({out})[0];
  out = (*modules_.at("relu"))({out})[0];
  out = (*modules_.at("layer1"))({out})[0];
  out = (*modules_.at("layer2"))({out})[0];
  out = (*modules_.at("layer3"))({out})[0];
  out = (*modules_.at("layer4"))({out})[0];
  out = (*modules_.at("avgpool"))({out})[0];
  out = (*modules_.at("flatten"))({out})[0];
  out = (*modules_.at("fc"))({out})[0];
  return {out};
}

}  // namespace infini_train::cifar10
