#include "infini_train/include/nn/modules/vision.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride, Device device)
    : CloneableModule(kType) {
  CHECK(stride == 1 || stride == 2);
  device_ = device;
  modules_["conv1"] = std::make_shared<Conv2d>(in_channels, out_channels, 3,
                                               stride, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f,
                                                  true, true, device);
  modules_["relu1"] = std::make_shared<ReLU>();
  modules_["conv2"] = std::make_shared<Conv2d>(out_channels, out_channels, 3, 1,
                                               1, 1, false, device);
  modules_["bn2"] = std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f,
                                                  true, true, device);
  modules_["relu2"] = std::make_shared<ReLU>();
  has_downsample_ = stride != 1 || in_channels != out_channels;
  if (has_downsample_) {
    modules_["downsample_conv"] = std::make_shared<Conv2d>(
        in_channels, out_channels, 1, stride, 0, 1, false, device);
    modules_["downsample_bn"] = std::make_shared<BatchNorm2d>(
        out_channels, 1e-5f, 0.1f, true, true, device);
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto identity = input_tensors[0];
  auto output = (*modules_["conv1"])({input_tensors[0]})[0];
  output = (*modules_["bn1"])({output})[0];
  output = (*modules_["relu1"])({output})[0];
  output = (*modules_["conv2"])({output})[0];
  output = (*modules_["bn2"])({output})[0];
  if (has_downsample_) {
    identity = (*modules_["downsample_conv"])({identity})[0];
    identity = (*modules_["downsample_bn"])({identity})[0];
  }
  return (*modules_["relu2"])({output->Add(identity)});
}

ResNet18::ResNet18(int64_t num_classes, Device device)
    : CloneableModule(kType) {
  CHECK_GT(num_classes, 0);
  device_ = device;
  modules_["conv1"] =
      std::make_shared<Conv2d>(3, 64, 3, 1, 1, 1, false, device);
  modules_["bn1"] =
      std::make_shared<BatchNorm2d>(64, 1e-5f, 0.1f, true, true, device);
  modules_["relu"] = std::make_shared<ReLU>();
  modules_["layer1"] = MakeLayer(64, 2, 1);
  modules_["layer2"] = MakeLayer(128, 2, 2);
  modules_["layer3"] = MakeLayer(256, 2, 2);
  modules_["layer4"] = MakeLayer(512, 2, 2);
  modules_["pool"] = std::make_shared<GlobalAvgPool2d>();
  modules_["fc"] = std::make_shared<Linear>(512, num_classes, true, device);
}

std::shared_ptr<Module> ResNet18::MakeLayer(int64_t out_channels,
                                            int64_t blocks, int64_t stride) {
  std::vector<std::shared_ptr<Module>> layers;
  layers.push_back(std::make_shared<BasicBlock>(in_channels_, out_channels,
                                                stride, device_));
  in_channels_ = out_channels * BasicBlock::kExpansion;
  for (int64_t index = 1; index < blocks; ++index) {
    layers.push_back(
        std::make_shared<BasicBlock>(in_channels_, out_channels, 1, device_));
  }
  return std::make_shared<Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto output = (*modules_["conv1"])({input_tensors[0]})[0];
  output = (*modules_["bn1"])({output})[0];
  output = (*modules_["relu"])({output})[0];
  output = (*modules_["layer1"])({output})[0];
  output = (*modules_["layer2"])({output})[0];
  output = (*modules_["layer3"])({output})[0];
  output = (*modules_["layer4"])({output})[0];
  output = (*modules_["pool"])({output})[0];
  return (*modules_["fc"])({output});
}

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio,
                                   Device device)
    : CloneableModule(kType) {
  CHECK(stride == 1 || stride == 2);
  CHECK_GT(expand_ratio, 0);
  device_ = device;
  const int64_t hidden_channels = in_channels * expand_ratio;
  use_residual_ = stride == 1 && in_channels == out_channels;

  std::vector<std::shared_ptr<Module>> layers;
  if (expand_ratio != 1) {
    layers.push_back(std::make_shared<Conv2d>(in_channels, hidden_channels, 1,
                                              1, 0, 1, false, device));
    layers.push_back(std::make_shared<BatchNorm2d>(hidden_channels, 1e-5f, 0.1f,
                                                   true, true, device));
    layers.push_back(std::make_shared<ReLU6>());
  }
  layers.push_back(std::make_shared<Conv2d>(hidden_channels, hidden_channels, 3,
                                            stride, 1, hidden_channels, false,
                                            device));
  layers.push_back(std::make_shared<BatchNorm2d>(hidden_channels, 1e-5f, 0.1f,
                                                 true, true, device));
  layers.push_back(std::make_shared<ReLU6>());
  layers.push_back(std::make_shared<Conv2d>(hidden_channels, out_channels, 1, 1,
                                            0, 1, false, device));
  layers.push_back(std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f,
                                                 true, true, device));
  modules_["layers"] = std::make_shared<Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto output = (*modules_["layers"])(input_tensors)[0];
  if (use_residual_) {
    output = output->Add(input_tensors[0]);
  }
  return {output};
}

MobileNetV2::MobileNetV2(int64_t num_classes, Device device)
    : CloneableModule(kType) {
  CHECK_GT(num_classes, 0);
  device_ = device;
  std::vector<std::shared_ptr<Module>> features;
  features.push_back(
      std::make_shared<Conv2d>(3, 32, 3, 1, 1, 1, false, device));
  features.push_back(
      std::make_shared<BatchNorm2d>(32, 1e-5f, 0.1f, true, true, device));
  features.push_back(std::make_shared<ReLU6>());

  struct Stage {
    int64_t expand_ratio;
    int64_t channels;
    int64_t repeats;
    int64_t stride;
  };
  const std::vector<Stage> stages{{1, 16, 1, 1}, {6, 24, 2, 1}, {6, 32, 3, 2},
                                  {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2},
                                  {6, 320, 1, 1}};
  int64_t input_channels = 32;
  for (const auto &stage : stages) {
    for (int64_t index = 0; index < stage.repeats; ++index) {
      const int64_t stride = index == 0 ? stage.stride : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          input_channels, stage.channels, stride, stage.expand_ratio, device));
      input_channels = stage.channels;
    }
  }
  features.push_back(std::make_shared<Conv2d>(input_channels, 1280, 1, 1, 0, 1,
                                              false, device));
  features.push_back(
      std::make_shared<BatchNorm2d>(1280, 1e-5f, 0.1f, true, true, device));
  features.push_back(std::make_shared<ReLU6>());
  modules_["features"] = std::make_shared<Sequential>(std::move(features));
  modules_["pool"] = std::make_shared<GlobalAvgPool2d>();
  modules_["classifier"] =
      std::make_shared<Linear>(1280, num_classes, true, device);
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto output = (*modules_["features"])(input_tensors)[0];
  output = (*modules_["pool"])({output})[0];
  return (*modules_["classifier"])({output});
}

}  // namespace infini_train::nn
