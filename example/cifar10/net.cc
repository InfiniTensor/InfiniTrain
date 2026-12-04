#include "example/cifar10/net.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {

namespace {

int64_t MakeDivisible(float v, int64_t divisor, int64_t min_value = -1) {
  if (min_value < 0) {
    min_value = divisor;
  }
  int64_t new_v = std::max<int64_t>(
      min_value, static_cast<int64_t>(v + static_cast<float>(divisor) / 2.0f) /
                     divisor * divisor);
  if (static_cast<float>(new_v) < 0.9f * v) {
    new_v += divisor;
  }
  return new_v;
}

std::shared_ptr<nn::Module> MakeConvBNReLU6(int64_t in_planes,
                                            int64_t out_planes,
                                            int64_t kernel_size, int64_t stride,
                                            int64_t groups, float bn_eps,
                                            float bn_momentum, Device device) {
  const int64_t padding = (kernel_size - 1) / 2;
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.reserve(3);
  layers.push_back(
      std::make_shared<nn::Conv2d>(in_planes, out_planes, kernel_size, stride,
                                   padding, groups, /*bias=*/false, device));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(
      out_planes, bn_eps, bn_momentum, /*affine=*/true,
      /*track_running_stats=*/true, device));
  layers.push_back(std::make_shared<nn::ReLU6>());
  return std::make_shared<nn::Sequential>(std::move(layers));
}

}  // namespace

BasicBlock::BasicBlock(int64_t in_planes, int64_t planes, int64_t stride,
                       float bn_eps, float bn_momentum, Device device)
    : CloneableModule(kType) {
  device_ = device;
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      in_planes, planes, /*kernel_size=*/3, stride, /*padding=*/1,
      /*groups=*/1, /*bias=*/false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(
      planes, bn_eps, bn_momentum, /*affine=*/true,
      /*track_running_stats=*/true, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(
      planes, planes, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
      /*groups=*/1, /*bias=*/false, device);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(
      planes, bn_eps, bn_momentum, /*affine=*/true,
      /*track_running_stats=*/true, device);

  if (stride != 1 || in_planes != planes * kExpansion) {
    has_downsample_ = true;
    std::vector<std::shared_ptr<nn::Module>> ds_layers;
    ds_layers.reserve(2);
    ds_layers.push_back(std::make_shared<nn::Conv2d>(
        in_planes, planes * kExpansion, /*kernel_size=*/1, stride,
        /*padding=*/0, /*groups=*/1, /*bias=*/false, device));
    ds_layers.push_back(std::make_shared<nn::BatchNorm2d>(
        planes * kExpansion, bn_eps, bn_momentum, /*affine=*/true,
        /*track_running_stats=*/true, device));
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(ds_layers));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U) << "BasicBlock expects 1 input tensor";
  const auto x = input_tensors[0];
  auto out = (*modules_["conv1"])({x});
  out = (*modules_["bn1"])(out);
  out = (*modules_["relu"])(out);
  out = (*modules_["conv2"])(out);
  out = (*modules_["bn2"])(out);

  auto identity = x;
  if (has_downsample_) {
    identity = (*modules_["downsample"])({x})[0];
  }
  return (*modules_["relu"])({out[0] + identity});
}

CifarResNet18::CifarResNet18(const CifarResNet18Config &config, Device device)
    : CloneableModule(kType), in_planes_(config.stem_out_channels) {
  CHECK_EQ(config.stages.size(), 4U)
      << "CifarResNet18 expects 4 stages, got " << config.stages.size();
  device_ = device;

  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      config.in_channels, in_planes_, config.stem_kernel_size,
      config.stem_stride, config.stem_padding, /*groups=*/1, /*bias=*/false,
      device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(
      in_planes_, config.bn_eps, config.bn_momentum, /*affine=*/true,
      /*track_running_stats=*/true, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  modules_["layer1"] =
      MakeStage(config.stages[0], config.bn_eps, config.bn_momentum, device);
  modules_["layer2"] =
      MakeStage(config.stages[1], config.bn_eps, config.bn_momentum, device);
  modules_["layer3"] =
      MakeStage(config.stages[2], config.bn_eps, config.bn_momentum, device);
  modules_["layer4"] =
      MakeStage(config.stages[3], config.bn_eps, config.bn_momentum, device);

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["fc"] = std::make_shared<nn::Linear>(
      config.stages.back().out_channels * BasicBlock::kExpansion,
      config.num_classes, /*bias=*/true, device);

  InitWeights();
}

std::shared_ptr<nn::Module> CifarResNet18::MakeStage(
    const ResNetStageConfig &stage, float bn_eps, float bn_momentum,
    Device device) {
  CHECK_GT(stage.num_blocks, 0) << "ResNet stage num_blocks must be > 0";
  std::vector<std::shared_ptr<nn::Module>> blocks;
  blocks.reserve(static_cast<size_t>(stage.num_blocks));

  blocks.push_back(std::make_shared<BasicBlock>(in_planes_, stage.out_channels,
                                                stage.stride, bn_eps,
                                                bn_momentum, device));
  in_planes_ = stage.out_channels * BasicBlock::kExpansion;
  for (int64_t i = 1; i < stage.num_blocks; ++i) {
    blocks.push_back(std::make_shared<BasicBlock>(
        in_planes_, stage.out_channels, /*stride=*/1, bn_eps, bn_momentum,
        device));
  }
  return std::make_shared<nn::Sequential>(std::move(blocks));
}

void CifarResNet18::InitWeights() {
  Apply([](nn::Module *m) {
    if (m->type() == nn::Conv2d::kType) {
      nn::init::KaimingNormal(
          *m->mutable_parameter(nn::Conv2d::kParamWeightName), 0.0f,
          nn::init::KaimingMode::kFanOut, nn::init::NonLinearityType::kReLU);
      if (m->has_parameter(nn::Conv2d::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::Conv2d::kParamBiasName));
      }
    } else if (m->type() == nn::BatchNorm2d::kType) {
      if (m->has_parameter(nn::BatchNorm2d::kParamWeightName)) {
        nn::init::Ones(
            *m->mutable_parameter(nn::BatchNorm2d::kParamWeightName));
      }
      if (m->has_parameter(nn::BatchNorm2d::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::BatchNorm2d::kParamBiasName));
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> CifarResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U) << "CifarResNet18 expects 1 input tensor";
  auto x = (*modules_["conv1"])({input_tensors[0]});
  x = (*modules_["bn1"])(x);
  x = (*modules_["relu"])(x);
  x = (*modules_["layer1"])({x[0]});
  x = (*modules_["layer2"])({x[0]});
  x = (*modules_["layer3"])({x[0]});
  x = (*modules_["layer4"])({x[0]});
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  return (*modules_["fc"])(x);
}

InvertedResidual::InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                                   int64_t expand_ratio, float bn_eps,
                                   float bn_momentum, Device device)
    : CloneableModule(kType) {
  CHECK(stride == 1 || stride == 2)
      << "InvertedResidual stride must be 1 or 2, got " << stride;
  device_ = device;
  const int64_t hidden_dim = static_cast<int64_t>(std::llround(
      static_cast<double>(inp) * static_cast<double>(expand_ratio)));
  use_res_connect_ = (stride == 1 && inp == oup);

  std::vector<std::shared_ptr<nn::Module>> layers;
  if (expand_ratio != 1) {
    layers.push_back(MakeConvBNReLU6(inp, hidden_dim, /*kernel_size=*/1,
                                     /*stride=*/1, /*groups=*/1, bn_eps,
                                     bn_momentum, device));
  }
  layers.push_back(MakeConvBNReLU6(hidden_dim, hidden_dim, /*kernel_size=*/3,
                                   stride, /*groups=*/hidden_dim, bn_eps,
                                   bn_momentum, device));
  layers.push_back(std::make_shared<nn::Conv2d>(
      hidden_dim, oup, /*kernel_size=*/1, /*stride=*/1, /*padding=*/0,
      /*groups=*/1, /*bias=*/false, device));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(
      oup, bn_eps, bn_momentum, /*affine=*/true, /*track_running_stats=*/true,
      device));
  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U)
      << "InvertedResidual expects 1 input tensor";
  const auto x = input_tensors[0];
  auto out = (*modules_["conv"])({x})[0];
  if (use_res_connect_) {
    return {x + out};
  }
  return {out};
}

CifarMobileNetV2::CifarMobileNetV2(const CifarMobileNetV2Config &config,
                                   Device device)
    : CloneableModule(kType) {
  device_ = device;
  int64_t input_channel = MakeDivisible(
      static_cast<float>(config.stem_out_channels) * config.width_mult,
      config.round_nearest);
  const int64_t last_channel =
      MakeDivisible(static_cast<float>(config.last_channel) *
                        std::max(1.0f, config.width_mult),
                    config.round_nearest);

  std::vector<std::shared_ptr<nn::Module>> features;
  features.push_back(
      MakeConvBNReLU6(config.in_channels, input_channel,
                      config.stem_kernel_size, config.stem_stride, /*groups=*/1,
                      config.bn_eps, config.bn_momentum, device));

  for (const auto &setting : config.inverted_residual_setting) {
    const int64_t output_channel = MakeDivisible(
        static_cast<float>(setting.out_channels) * config.width_mult,
        config.round_nearest);
    for (int64_t i = 0; i < setting.num_blocks; ++i) {
      const int64_t stride = (i == 0) ? setting.stride : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          input_channel, output_channel, stride, setting.expand_ratio,
          config.bn_eps, config.bn_momentum, device));
      input_channel = output_channel;
    }
  }

  features.push_back(MakeConvBNReLU6(
      input_channel, last_channel, /*kernel_size=*/1, /*stride=*/1,
      /*groups=*/1, config.bn_eps, config.bn_momentum, device));

  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["classifier"] = std::make_shared<nn::Linear>(
      last_channel, config.num_classes, /*bias=*/true, device);

  InitWeights();
}

void CifarMobileNetV2::InitWeights() {
  Apply([](nn::Module *m) {
    if (m->type() == nn::Conv2d::kType) {
      nn::init::KaimingNormal(
          *m->mutable_parameter(nn::Conv2d::kParamWeightName), 0.0f,
          nn::init::KaimingMode::kFanOut, nn::init::NonLinearityType::kReLU);
      if (m->has_parameter(nn::Conv2d::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::Conv2d::kParamBiasName));
      }
    } else if (m->type() == nn::BatchNorm2d::kType) {
      if (m->has_parameter(nn::BatchNorm2d::kParamWeightName)) {
        nn::init::Ones(
            *m->mutable_parameter(nn::BatchNorm2d::kParamWeightName));
      }
      if (m->has_parameter(nn::BatchNorm2d::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::BatchNorm2d::kParamBiasName));
      }
    } else if (m->type() == nn::Linear::kType) {
      nn::init::Normal(*m->mutable_parameter(nn::Linear::kParamWeightName),
                       0.0f, 0.01f);
      if (m->has_parameter(nn::Linear::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::Linear::kParamBiasName));
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> CifarMobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U)
      << "CifarMobileNetV2 expects 1 input tensor";
  auto x = (*modules_["features"])({input_tensors[0]});
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  return (*modules_["classifier"])(x);
}

std::shared_ptr<nn::Module> CreateVisionModel(const std::string &model_name,
                                              int64_t num_classes,
                                              Device device) {
  if (model_name == "resnet18") {
    CifarResNet18Config cfg;
    cfg.num_classes = num_classes;
    return std::make_shared<CifarResNet18>(cfg, device);
  }
  if (model_name == "mobilenetv2") {
    CifarMobileNetV2Config cfg;
    cfg.num_classes = num_classes;
    return std::make_shared<CifarMobileNetV2>(cfg, device);
  }
  LOG(FATAL) << "Unsupported vision model: '" << model_name
             << "' (expected 'resnet18' or 'mobilenetv2')";
  return nullptr;
}

}  // namespace infini_train::vision
