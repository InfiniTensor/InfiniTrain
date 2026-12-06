#include "example/cifar10/models.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"

using infini_train::Device;
using infini_train::Tensor;

namespace infini_train::nn {
namespace {
void FillNormal(const std::shared_ptr<Tensor> &tensor, float std,
                std::mt19937 &generator) {
  std::normal_distribution<float> dist(0.0f, std);
  std::vector<float> buffer(tensor->NumElements());
  for (auto &value : buffer) {
    value = dist(generator);
  }
  auto host = std::make_shared<Tensor>(buffer.data(), tensor->Dims(),
                                       DataType::kFLOAT32, Device());
  tensor->CopyFrom(host);
}

}  // namespace

// Mirrors torchvision's ResNet/MobileNetV2 initialisation so the competition
// recipe (SGD lr=0.1, momentum=0.9) is as stable as the PyTorch reference:
// kaiming_normal(fan_out) for convolutions, identity BatchNorm, and
// normal(0, 0.01) for the classifier. ResNet additionally zero-initialises the
// second BatchNorm of every residual block.
void InitModelParameters(Module &model, bool zero_init_bn2) {
  // A single generator for the whole model keeps every tensor independent;
  // the framework default re-seeds per tensor, which makes same-shaped layers
  // start from identical filters.
  std::mt19937 generator(0);
  const auto parameters = model.NamedParameters();
  for (const auto &[name, param] : parameters) {
    const auto &dims = param->Dims();
    if (dims.size() == 4) {
      const auto [fan_in, fan_out] = init::CalculateFanInAndFanOut(param);
      (void)fan_in;
      FillNormal(param, std::sqrt(2.0f / static_cast<float>(fan_out)),
                 generator);
    } else if (dims.size() == 2) {
      FillNormal(param, 0.01f, generator);
    } else if (name.ends_with(".weight")) {
      param->Fill(1.0f);
    } else {
      param->Fill(0.0f);
    }
  }
  if (zero_init_bn2) {
    for (const auto &[name, param] : parameters) {
      if (name.ends_with(".bn2.weight")) {
        param->Fill(0.0f);
      }
    }
  }
  for (const auto &[name, buffer] : model.NamedBuffers()) {
    if (name.ends_with("running_mean")) {
      buffer->Fill(0.0f);
    } else if (name.ends_with("running_var")) {
      buffer->Fill(1.0f);
    }
  }
}

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride, Device device)
    : CloneableModule(kType) {
  device_ = device;
  has_shortcut_ = stride != 1 || in_channels != out_channels;
  modules_["conv1"] = std::make_shared<Conv2d>(in_channels, out_channels, 3,
                                               stride, 1, 1, false, 1, device);
  modules_["bn1"] =
      std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f, device);
  modules_["relu"] = std::make_shared<ReLU>();
  modules_["conv2"] = std::make_shared<Conv2d>(out_channels, out_channels, 3, 1,
                                               1, 1, false, 1, device);
  modules_["bn2"] =
      std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f, device);
  if (has_shortcut_) {
    std::vector<std::shared_ptr<Module>> layers;
    layers.push_back(std::make_shared<Conv2d>(in_channels, out_channels, 1,
                                              stride, 0, 1, false, 1, device));
    layers.push_back(
        std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f, device));
    modules_["shortcut"] = std::make_shared<Sequential>(std::move(layers));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = input_tensors[0];
  auto y = (*modules_["conv1"])({x})[0];
  y = (*modules_["bn1"])({y})[0];
  y = (*modules_["relu"])({y})[0];
  y = (*modules_["conv2"])({y})[0];
  y = (*modules_["bn2"])({y})[0];
  auto shortcut = has_shortcut_ ? (*modules_["shortcut"])({x})[0] : x;
  y = y->Add(shortcut);
  y = (*modules_["relu"])({y})[0];
  return {y};
}

ResNet18::ResNet18(int64_t num_classes, Device device)
    : CloneableModule(kType) {
  device_ = device;
  modules_["conv1"] =
      std::make_shared<Conv2d>(3, 64, 3, 1, 1, 1, false, 1, device);
  modules_["bn1"] = std::make_shared<BatchNorm2d>(64, 1e-5f, 0.1f, device);
  modules_["relu"] = std::make_shared<ReLU>();

  const std::vector<int64_t> channels = {64, 128, 256, 512};
  for (int64_t stage = 0; stage < 4; ++stage) {
    for (int64_t block = 0; block < 2; ++block) {
      // The first block of a stage may need a projection; subsequent blocks
      // consume the stage's own output width.
      const int64_t in_ch = block == 0 ? (stage == 0 ? 64 : channels[stage - 1])
                                       : channels[stage];
      const int64_t stride = stage > 0 && block == 0 ? 2 : 1;
      const std::string name =
          "layer" + std::to_string(stage + 1) + "_" + std::to_string(block);
      modules_[name] =
          std::make_shared<BasicBlock>(in_ch, channels[stage], stride, device);
    }
  }
  modules_["gap"] = std::make_shared<AdaptiveAvgPool2d>();
  modules_["flatten"] = std::make_shared<Flatten>();
  modules_["fc"] = std::make_shared<Linear>(512, num_classes, true, device);
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = (*modules_["conv1"])(input_tensors)[0];
  x = (*modules_["bn1"])({x})[0];
  x = (*modules_["relu"])({x})[0];
  for (int64_t stage = 1; stage <= 4; ++stage) {
    for (int64_t block = 0; block < 2; ++block) {
      const std::string name =
          "layer" + std::to_string(stage) + "_" + std::to_string(block);
      x = (*modules_[name])({x})[0];
    }
  }
  x = (*modules_["gap"])({x})[0];
  x = (*modules_["flatten"])({x})[0];
  return (*modules_["fc"])({x});
}

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio,
                                   Device device)
    : CloneableModule(kType) {
  device_ = device;
  const int64_t hidden = in_channels * expand_ratio;
  has_residual_ = stride == 1 && in_channels == out_channels;
  modules_["expand"] = std::make_shared<Conv2d>(in_channels, hidden, 1, 1, 0, 1,
                                                false, 1, device);
  modules_["bn_expand"] =
      std::make_shared<BatchNorm2d>(hidden, 1e-5f, 0.1f, device);
  modules_["relu_expand"] = std::make_shared<ReLU6>();
  modules_["depthwise"] = std::make_shared<Conv2d>(hidden, hidden, 3, stride, 1,
                                                   hidden, false, 1, device);
  modules_["bn_depthwise"] =
      std::make_shared<BatchNorm2d>(hidden, 1e-5f, 0.1f, device);
  modules_["relu_depthwise"] = std::make_shared<ReLU6>();
  modules_["project"] = std::make_shared<Conv2d>(hidden, out_channels, 1, 1, 0,
                                                 1, false, 1, device);
  modules_["bn_project"] =
      std::make_shared<BatchNorm2d>(out_channels, 1e-5f, 0.1f, device);
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = input_tensors[0];
  auto y = (*modules_["expand"])({x})[0];
  y = (*modules_["bn_expand"])({y})[0];
  y = (*modules_["relu_expand"])({y})[0];
  y = (*modules_["depthwise"])({y})[0];
  y = (*modules_["bn_depthwise"])({y})[0];
  y = (*modules_["relu_depthwise"])({y})[0];
  y = (*modules_["project"])({y})[0];
  y = (*modules_["bn_project"])({y})[0];
  if (has_residual_) {
    y = y->Add(x);
  }
  return {y};
}

// (expand_ratio, out_channels, repeats, stride) from the PyTorch torchvision
// MobileNetV2 configuration.
MobileNetV2::MobileNetV2(int64_t num_classes, Device device)
    : CloneableModule(kType) {
  device_ = device;
  modules_["conv1"] =
      std::make_shared<Conv2d>(3, 32, 3, 1, 1, 1, false, 1, device);
  modules_["bn1"] = std::make_shared<BatchNorm2d>(32, 1e-5f, 0.1f, device);
  modules_["relu"] = std::make_shared<ReLU6>();

  struct StageCfg {
    int64_t t, c, n, s;
  };
  const std::vector<StageCfg> config = {
      {1, 16, 1, 1}, {6, 24, 2, 2},  {6, 32, 3, 2}, {6, 64, 4, 2},
      {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1}};
  int64_t in_ch = 32;
  int64_t idx = 0;
  for (const auto &cfg : config) {
    for (int64_t i = 0; i < cfg.n; ++i) {
      const int64_t stride = i == 0 ? cfg.s : 1;
      const std::string name = "block" + std::to_string(idx++);
      modules_[name] = std::make_shared<InvertedResidual>(in_ch, cfg.c, stride,
                                                          cfg.t, device);
      in_ch = cfg.c;
    }
  }
  modules_["conv_final"] =
      std::make_shared<Conv2d>(in_ch, 1280, 1, 1, 0, 1, false, 1, device);
  modules_["bn_final"] =
      std::make_shared<BatchNorm2d>(1280, 1e-5f, 0.1f, device);
  modules_["relu_final"] = std::make_shared<ReLU6>();
  modules_["gap"] = std::make_shared<AdaptiveAvgPool2d>();
  modules_["flatten"] = std::make_shared<Flatten>();
  modules_["fc"] = std::make_shared<Linear>(1280, num_classes, true, device);
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = (*modules_["conv1"])(input_tensors)[0];
  x = (*modules_["bn1"])({x})[0];
  x = (*modules_["relu"])({x})[0];
  for (int64_t i = 0; i < 17; ++i) {
    x = (*modules_["block" + std::to_string(i)])({x})[0];
  }
  x = (*modules_["conv_final"])({x})[0];
  x = (*modules_["bn_final"])({x})[0];
  x = (*modules_["relu_final"])({x})[0];
  x = (*modules_["gap"])({x})[0];
  x = (*modules_["flatten"])({x})[0];
  return (*modules_["fc"])({x});
}
}  // namespace infini_train::nn
