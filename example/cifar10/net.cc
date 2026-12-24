#include "example/cifar10/net.h"

#include <stddef.h>

#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/convolution.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
ResNetConfig ReadResNetConfig(const std::string &path) {
  std::ifstream input(path);
  CHECK(input) << "Cannot read model configuration: " << path;
  ResNetConfig config;
  input >> config.num_classes >> config.eps >> config.momentum;
  for (size_t stage = 0; stage < config.channels.size(); ++stage) {
    input >> config.channels[stage] >> config.blocks[stage];
  }
  CHECK(input) << "Invalid ResNet configuration: " << path;
  std::string trailing;
  CHECK(!(input >> trailing)) << "Unexpected configuration field";
  return config;
}

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride, float eps, float momentum)
    : CloneableModule("BasicBlock") {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(in_channels, out_channels, 3,
                                                   stride, 1, 1, false);
  modules_["bn1"] =
      std::make_shared<nn::BatchNorm2d>(out_channels, eps, momentum);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(out_channels, out_channels,
                                                   3, 1, 1, 1, false);
  modules_["bn2"] =
      std::make_shared<nn::BatchNorm2d>(out_channels, eps, momentum);
  if (stride != 1 || in_channels != out_channels) {
    std::vector<std::shared_ptr<nn::Module>> shortcut{
        std::make_shared<nn::Conv2d>(in_channels, out_channels, 1, stride, 0, 1,
                                     false),
        std::make_shared<nn::BatchNorm2d>(out_channels, eps, momentum)};
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(shortcut));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto identity = inputs[0];
  auto output = (*modules_.at("conv1"))(inputs);
  output = (*modules_.at("bn1"))(output);
  output = (*modules_.at("relu"))(output);
  output = (*modules_.at("conv2"))(output);
  output = (*modules_.at("bn2"))(output);
  if (modules_.contains("downsample")) {
    identity = (*modules_.at("downsample"))(inputs)[0];
  }
  return (*modules_.at("relu"))({output[0]->Add(identity)});
}

ResNet18::ResNet18(const ResNetConfig &config, uint32_t seed)
    : CloneableModule("ResNet18") {
  CHECK_EQ(config.num_classes, 10);
  CHECK_GT(config.eps, 0.0f);
  CHECK_GE(config.momentum, 0.0f);
  CHECK_LE(config.momentum, 1.0f);
  CHECK((config.channels == std::array<int64_t, 4>{64, 128, 256, 512}));
  CHECK((config.blocks == std::array<int64_t, 4>{2, 2, 2, 2}));
  int64_t in_channels = config.channels[0];
  modules_["conv1"] =
      std::make_shared<nn::Conv2d>(3, in_channels, 3, 1, 1, 1, false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(in_channels, config.eps,
                                                      config.momentum);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  for (size_t stage = 0; stage < config.channels.size(); ++stage) {
    std::vector<std::shared_ptr<nn::Module>> blocks;
    for (int64_t block = 0; block < config.blocks[stage]; ++block) {
      const int64_t stride = stage > 0 && block == 0 ? 2 : 1;
      blocks.push_back(
          std::make_shared<BasicBlock>(in_channels, config.channels[stage],
                                       stride, config.eps, config.momentum));
      in_channels = config.channels[stage];
    }
    modules_["layer" + std::to_string(stage + 1)] =
        std::make_shared<nn::Sequential>(std::move(blocks));
  }
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["fc"] =
      std::make_shared<nn::Linear>(in_channels, config.num_classes);

  // Initialize on CPU in stable name order. The reference script imports the
  // exact tensors for alignment, since C++ and PyTorch use different RNGs.
  std::mt19937 generator(seed);
  const auto state_dict = StateDict();
  const std::map<std::string, std::shared_ptr<Tensor>> state(state_dict.begin(),
                                                             state_dict.end());
  for (const auto &[name, parameter] : state) {
    if (!name.ends_with("weight") && !name.ends_with("bias")) {
      continue;
    }
    const auto &dims = parameter->Dims();
    if (dims.size() == 4) {
      const float std = std::sqrt(2.0f / (dims[0] * dims[2] * dims[3]));
      nn::init::Normal(parameter, 0.0f, std, std::mt19937(generator()));
    } else if (name.starts_with("fc.")) {
      const float bound = 1.0f / std::sqrt(static_cast<float>(in_channels));
      nn::init::Uniform(parameter, -bound, bound, std::mt19937(generator()));
    } else if (name.ends_with("weight")) {
      nn::init::Ones(parameter);
    } else {
      nn::init::Zeros(parameter);
    }
  }
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  CHECK_EQ(inputs[0]->Dims().size(), 4);
  CHECK_EQ(inputs[0]->Dims()[1], 3);
  auto output = (*modules_.at("conv1"))(inputs);
  output = (*modules_.at("bn1"))(output);
  output = (*modules_.at("relu"))(output);
  for (int stage = 1; stage <= 4; ++stage) {
    output = (*modules_.at("layer" + std::to_string(stage)))(output);
  }
  output = (*modules_.at("avgpool"))(output);
  return (*modules_.at("fc"))({output[0]->Flatten(1)});
}

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio,
                                   float eps, float momentum)
    : nn::Module("InvertedResidual"),
      use_residual_(stride == 1 && in_channels == out_channels) {
  CHECK_GE(expand_ratio, 1);
  CHECK(stride == 1 || stride == 2);
  const int64_t expanded_channels = in_channels * expand_ratio;
  if (expand_ratio != 1) {
    modules_.emplace("expand_conv",
                     std::make_shared<nn::Conv2d>(
                         in_channels, expanded_channels, 1, 1, 0, 1, false));
    modules_.emplace("expand_bn", std::make_shared<nn::BatchNorm2d>(
                                      expanded_channels, eps, momentum));
    modules_.emplace("expand_relu", std::make_shared<nn::ReLU6>());
    layer_order_.insert(layer_order_.end(),
                        {"expand_conv", "expand_bn", "expand_relu"});
  }

  modules_.emplace(
      "depthwise_conv",
      std::make_shared<nn::Conv2d>(expanded_channels, expanded_channels, 3,
                                   stride, 1, expanded_channels, false));
  modules_.emplace("depthwise_bn", std::make_shared<nn::BatchNorm2d>(
                                       expanded_channels, eps, momentum));
  modules_.emplace("depthwise_relu", std::make_shared<nn::ReLU6>());
  modules_.emplace("project_conv",
                   std::make_shared<nn::Conv2d>(expanded_channels, out_channels,
                                                1, 1, 0, 1, false));
  modules_.emplace("project_bn", std::make_shared<nn::BatchNorm2d>(
                                     out_channels, eps, momentum));
  layer_order_.insert(layer_order_.end(),
                      {"depthwise_conv", "depthwise_bn", "depthwise_relu",
                       "project_conv", "project_bn"});
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto output = inputs[0];
  for (const auto &name : layer_order_) {
    output = (*modules_.at(name))({output})[0];
  }
  if (use_residual_) {
    output = output->Add(inputs[0]);
  }
  return {output};
}

MobileNetV2::MobileNetV2(int64_t num_classes, bool mobilenet_cifar_stem)
    : nn::Module("MobileNetV2") {
  CHECK_GT(num_classes, 0);
  const float eps = 1e-5f;
  const float momentum = 0.1f;
  int64_t current_channels = 32;
  int64_t feature_index = 0;

  modules_.emplace(
      "features.0.conv",
      std::make_shared<nn::Conv2d>(3, current_channels, 3,
                                   mobilenet_cifar_stem ? 1 : 2, 1, 1, false));
  modules_.emplace("features.0.bn", std::make_shared<nn::BatchNorm2d>(
                                        current_channels, eps, momentum));
  modules_.emplace("features.0.relu6", std::make_shared<nn::ReLU6>());
  feature_order_.push_back("features.0.conv");
  feature_order_.push_back("features.0.bn");
  feature_order_.push_back("features.0.relu6");
  ++feature_index;

  const std::array<std::array<int64_t, 4>, 7> settings = {{{1, 16, 1, 1},
                                                           {6, 24, 2, 2},
                                                           {6, 32, 3, 2},
                                                           {6, 64, 4, 2},
                                                           {6, 96, 3, 1},
                                                           {6, 160, 3, 2},
                                                           {6, 320, 1, 1}}};
  for (const auto &setting : settings) {
    const int64_t expand_ratio = setting[0];
    const int64_t out_channels = setting[1];
    const int64_t repeats = setting[2];
    const int64_t first_stride = setting[3];
    for (int64_t block = 0; block < repeats; ++block) {
      const int64_t stride =
          block == 0 && !(mobilenet_cifar_stem && feature_index == 2)
              ? first_stride
              : 1;
      const std::string name = "features." + std::to_string(feature_index++);
      modules_.emplace(name, std::make_shared<InvertedResidual>(
                                 current_channels, out_channels, stride,
                                 expand_ratio, eps, momentum));
      feature_order_.push_back(name);
      current_channels = out_channels;
    }
  }

  modules_.emplace("features.last_conv",
                   std::make_shared<nn::Conv2d>(current_channels, last_channel_,
                                                1, 1, 0, 1, false));
  modules_.emplace("features.last_bn", std::make_shared<nn::BatchNorm2d>(
                                           last_channel_, eps, momentum));
  modules_.emplace("features.last_relu6", std::make_shared<nn::ReLU6>());
  modules_.emplace("avgpool", std::make_shared<nn::AdaptiveAvgPool2d>(1));
  modules_.emplace("classifier",
                   std::make_shared<nn::Linear>(last_channel_, num_classes));
}

void MobileNetV2::InitializeWeights(uint32_t seed) {
  std::mt19937 generator(seed);
  for (const auto &[name, parameter] : NamedParameters()) {
    const auto dims = parameter->Dims();
    if (name.ends_with("bias")) {
      nn::init::Zeros(parameter);
    } else if (dims.size() == 4) {
      const float fan_out = static_cast<float>(dims[0] * dims[2] * dims[3]);
      nn::init::Normal(parameter, 0.0f, std::sqrt(2.0f / fan_out), generator);
    } else if (name == "classifier.weight") {
      nn::init::Normal(parameter, 0.0f, 0.01f, generator);
    } else if (name.ends_with("weight")) {
      nn::init::Ones(parameter);
    }
  }
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto output = inputs[0];
  for (const auto &name : feature_order_) {
    output = (*modules_.at(name))({output})[0];
  }
  output = (*modules_.at("features.last_conv"))({output})[0];
  output = (*modules_.at("features.last_bn"))({output})[0];
  output = (*modules_.at("features.last_relu6"))({output})[0];
  output = (*modules_.at("avgpool"))({output})[0];
  output = output->View({output->Dims()[0], last_channel_});
  output = (*modules_.at("classifier"))({output})[0];
  return {output};
}

}  // namespace infini_train::example::cifar10
