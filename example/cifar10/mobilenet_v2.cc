#include "example/cifar10/mobilenet_v2.h"

#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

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

ConvBNReLU6::ConvBNReLU6(int64_t in_planes, int64_t out_planes,
                         int64_t kernel_size, int64_t stride, int64_t groups,
                         float bn_eps, float bn_momentum, Device device) {
  int64_t padding = (kernel_size - 1) / 2;
  modules_["0"] =
      std::make_shared<nn::Conv2d>(in_planes, out_planes, kernel_size, stride,
                                   padding, 1, groups, false, device);
  modules_["1"] = std::make_shared<nn::BatchNorm2d>(
      out_planes, bn_eps, bn_momentum, true, true, device);
  modules_["2"] = std::make_shared<nn::ReLU6>();
}

std::vector<std::shared_ptr<Tensor>> ConvBNReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*modules_.at("0"))(input_tensors)[0];
  out = (*modules_.at("1"))({out})[0];
  out = (*modules_.at("2"))({out})[0];
  return {out};
}

InvertedResidual::InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                                   int64_t expand_ratio, float bn_eps,
                                   float bn_momentum, Device device) {
  CHECK(stride == 1 || stride == 2) << "InvertedResidual stride must be 1 or 2";
  use_res_connect_ = (stride == 1 && inp == oup);
  int64_t hidden_dim = static_cast<int64_t>(std::round(inp * expand_ratio));

  auto conv_seq = std::make_shared<nn::Sequential>();
  int layer_idx = 0;
  if (expand_ratio != 1) {
    conv_seq->AddModule(
        std::to_string(layer_idx++),
        std::make_shared<ConvBNReLU6>(inp, hidden_dim, 1, 1, 1, bn_eps,
                                      bn_momentum, device));
  }
  conv_seq->AddModule(
      std::to_string(layer_idx++),
      std::make_shared<ConvBNReLU6>(hidden_dim, hidden_dim, 3, stride,
                                    hidden_dim, bn_eps, bn_momentum, device));
  conv_seq->AddModule(std::to_string(layer_idx++),
                      std::make_shared<nn::Conv2d>(hidden_dim, oup, 1, 1, 0, 1,
                                                   1, false, device));
  conv_seq->AddModule(std::to_string(layer_idx++),
                      std::make_shared<nn::BatchNorm2d>(
                          oup, bn_eps, bn_momentum, true, true, device));

  modules_["conv"] = conv_seq;
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto &x = input_tensors[0];
  auto out = (*modules_.at("conv"))({x})[0];
  if (use_res_connect_) {
    return {x + out};
  }
  return {out};
}

MobileNetV2::MobileNetV2(int64_t num_classes, double width_mult,
                         int64_t stem_stride, int64_t stage2_stride,
                         float bn_eps, float bn_momentum, Device device) {
  auto make_divisible = [](double v, int64_t divisor = 8) -> int64_t {
    const int64_t min_val = divisor;
    const double div_d = static_cast<double>(divisor);
    int64_t new_v = std::max(
        min_val, static_cast<int64_t>(v + div_d / 2.0) / divisor * divisor);
    if (static_cast<double>(new_v) < 0.9 * v) {
      new_v += divisor;
    }
    return new_v;
  };

  const double wm = width_mult;
  int64_t input_channel = make_divisible(32.0 * wm);
  int64_t last_channel = make_divisible(1280.0 * std::max(1.0, wm));

  struct StageSetting {
    int64_t t, c, n, s;
  };
  std::vector<StageSetting> settings = {
      {1, 16, 1, 1},  {6, 24, 2, stage2_stride},
      {6, 32, 3, 2},  {6, 64, 4, 2},
      {6, 96, 3, 1},  {6, 160, 3, 2},
      {6, 320, 1, 1},
  };

  auto features = std::make_shared<nn::Sequential>();
  int block_idx = 0;
  features->AddModule(
      std::to_string(block_idx++),
      std::make_shared<ConvBNReLU6>(3, input_channel, 3, stem_stride, 1, bn_eps,
                                    bn_momentum, device));

  for (const auto &setting : settings) {
    int64_t output_channel =
        make_divisible(static_cast<double>(setting.c) * wm);
    for (int64_t i = 0; i < setting.n; ++i) {
      int64_t stride = (i == 0) ? setting.s : 1;
      features->AddModule(std::to_string(block_idx++),
                          std::make_shared<InvertedResidual>(
                              input_channel, output_channel, stride, setting.t,
                              bn_eps, bn_momentum, device));
      input_channel = output_channel;
    }
  }

  features->AddModule(
      std::to_string(block_idx++),
      std::make_shared<ConvBNReLU6>(input_channel, last_channel, 1, 1, 1,
                                    bn_eps, bn_momentum, device));

  modules_["features"] = features;
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["classifier"] =
      std::make_shared<nn::Linear>(last_channel, num_classes, true, device);

  ResetParameters();
}

void MobileNetV2::ResetParameters() {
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
        nn::init::Normal(*linear->mutable_parameter("weight"), 0.0f, 0.01f);
      }
      if (linear->has_parameter("bias")) {
        nn::init::Zeros(*linear->mutable_parameter("bias"));
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*modules_.at("features"))(input_tensors)[0];
  out = (*modules_.at("avgpool"))({out})[0];
  out = (*modules_.at("flatten"))({out})[0];
  out = (*modules_.at("classifier"))({out})[0];
  return {out};
}

}  // namespace infini_train::cifar10
