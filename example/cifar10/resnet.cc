#include "example/cifar10/resnet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {
bool UseVisionFusion() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DISABLE_FUSION");
    return !(env != nullptr &&
             (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0));
  }();
  return enabled;
}

bool UseBnAddFusion() {
  static const bool enabled = []() {
    if (!UseVisionFusion()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_DISABLE_BN_ADD_FUSION");
    return !(env != nullptr &&
             (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0));
  }();
  return enabled;
}

bool UseFusedBnWino() {
  static const bool enabled = []() {
    if (!UseVisionFusion()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_FUSED_BN_WINO");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool UseConvBnStatsFusion() {
  static const bool enabled = []() {
    if (!UseVisionFusion()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_V24_CONV_BN_STATS");
    return env == nullptr || std::atoi(env) != 0;
  }();
  return enabled;
}
}  // namespace

BasicBlock::BasicBlock(int64_t inplanes, int64_t planes, int64_t stride,
                       std::shared_ptr<nn::Sequential> downsample,
                       Device device)
    : CloneableModule(kType), has_downsample_(downsample != nullptr) {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(inplanes, planes, 3, stride,
                                                   1, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(planes, 1e-5f, 0.1f, true,
                                                      true, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(planes, planes, 3, 1, 1, 1,
                                                   1, false, device);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(planes, 1e-5f, 0.1f, true,
                                                      true, device);
  if (has_downsample_) {
    modules_["downsample"] = std::move(downsample);
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &x = input_tensors[0];

  auto *bn1 = static_cast<nn::BatchNorm2d *>(modules_["bn1"].get());
  auto *bn2 = static_cast<nn::BatchNorm2d *>(modules_["bn2"].get());
  std::shared_ptr<Tensor> out;
  std::shared_ptr<Tensor> pre_mean1;
  std::shared_ptr<Tensor> pre_invstd1;
  const auto &x_dims = x->Dims();
  const bool use_conv_bn_stats = UseConvBnStatsFusion();
  const bool try_conv1_bn_stats =
      use_conv_bn_stats && UseFusedBnWino() && bn1->is_training() &&
      x->GetDevice().IsCUDA() && x->Dtype() == DataType::kBFLOAT16 &&
      x_dims.size() == 4 && x_dims[2] == x_dims[3] &&
      (x_dims[2] <= 16 || x_dims[0] <= 128);
  if (try_conv1_bn_stats) {
    auto c1_out = static_cast<nn::Conv2d *>(modules_["conv1"].get())
                      ->ForwardWithBnStats({x}, bn1->running_mean_buffer(),
                                           bn1->running_var_buffer(),
                                           bn1->num_batches_tracked_buffer(),
                                           bn1->momentum(), bn1->eps());
    out = std::move(c1_out[0]);
    pre_mean1 = std::move(c1_out[1]);
    pre_invstd1 = std::move(c1_out[2]);
  } else {
    out = (*modules_["conv1"])({x})[0];
  }
  const auto &o_dims = out->Dims();
  const bool can_fuse_bn_wino = UseFusedBnWino() && out->GetDevice().IsCUDA() &&
                                o_dims.size() == 4 && o_dims[2] == o_dims[3] &&
                                (o_dims[2] == 4 || o_dims[2] == 8 ||
                                 o_dims[2] == 16 || o_dims[2] == 32) &&
                                (out->Dtype() == DataType::kFLOAT32 ||
                                 out->Dtype() == DataType::kBFLOAT16);
  std::shared_ptr<Tensor> pre_mean2;
  std::shared_ptr<Tensor> pre_invstd2;
  if (can_fuse_bn_wino) {
    const bool want_bn2_stats = use_conv_bn_stats && UseBnAddFusion() &&
                                bn2->is_training() &&
                                out->Dtype() == DataType::kBFLOAT16 &&
                                o_dims[2] == 16 && o_dims[0] * 256 > 32768;
    out = bn1->ForwardWithConv3x3ReLU(
        {out, modules_["conv2"]->parameter(nn::Conv2d::kParamWeightName)},
        pre_mean1, pre_invstd1, want_bn2_stats ? bn2 : nullptr,
        want_bn2_stats ? &pre_mean2 : nullptr,
        want_bn2_stats ? &pre_invstd2 : nullptr)[0];
  } else {
    if (UseVisionFusion()) {
      out = bn1->ForwardWithActivation({out}, 1, pre_mean1, pre_invstd1)[0];
    } else {
      out = (*modules_["bn1"])({out})[0];
      out = (*modules_["relu"])({out})[0];
    }
    out = (*modules_["conv2"])({out})[0];
  }
  auto identity = has_downsample_ ? (*modules_["downsample"])({x})[0] : x;
  if (UseBnAddFusion()) {
    out = bn2->ForwardWithAddActivation({out, identity}, 1, pre_mean2,
                                        pre_invstd2)[0];
  } else {
    out = (*modules_["bn2"])({out})[0];
    if (UseVisionFusion()) {
      out = std::make_shared<autograd::AddReLU>()->Apply({out, identity})[0];
    } else {
      out = std::make_shared<autograd::Add>()->Apply({out, identity})[0];
      out = (*modules_["relu"])({out})[0];
    }
  }
  return {out};
}

ResNet::ResNet(const std::array<int64_t, 4> &layers, int64_t num_classes,
               bool cifar_stem, Device device, uint64_t seed)
    : CloneableModule(kType), cifar_stem_(cifar_stem) {
  if (cifar_stem_) {
    modules_["conv1"] =
        std::make_shared<nn::Conv2d>(3, 64, 3, 1, 1, 1, 1, false, device);
  } else {
    modules_["conv1"] =
        std::make_shared<nn::Conv2d>(3, 64, 7, 2, 3, 1, 1, false, device);
  }
  modules_["bn1"] =
      std::make_shared<nn::BatchNorm2d>(64, 1e-5f, 0.1f, true, true, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  if (!cifar_stem_) {
    modules_["maxpool"] = std::make_shared<nn::MaxPool2d>(3, 2, 1);
  }

  modules_["layer1"] = MakeLayer(64, layers[0], 1, device);
  modules_["layer2"] = MakeLayer(128, layers[1], 2, device);
  modules_["layer3"] = MakeLayer(256, layers[2], 2, device);
  modules_["layer4"] = MakeLayer(512, layers[3], 2, device);
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(512 * BasicBlock::kExpansion,
                                                num_classes, true, device);

  InitializeWeights(seed);
}

std::shared_ptr<nn::Sequential> ResNet::MakeLayer(int64_t planes,
                                                  int64_t blocks,
                                                  int64_t stride,
                                                  Device device) {
  std::shared_ptr<nn::Sequential> downsample = nullptr;
  if (stride != 1 || inplanes_ != planes * BasicBlock::kExpansion) {
    std::vector<std::shared_ptr<nn::Module>> ds_layers;
    ds_layers.push_back(
        std::make_shared<nn::Conv2d>(inplanes_, planes * BasicBlock::kExpansion,
                                     1, stride, 0, 1, 1, false, device));
    ds_layers.push_back(std::make_shared<nn::BatchNorm2d>(
        planes * BasicBlock::kExpansion, 1e-5f, 0.1f, true, true, device));
    downsample = std::make_shared<nn::Sequential>(std::move(ds_layers));
  }

  std::vector<std::shared_ptr<nn::Module>> stage_blocks;
  stage_blocks.push_back(std::make_shared<BasicBlock>(inplanes_, planes, stride,
                                                      downsample, device));
  inplanes_ = planes * BasicBlock::kExpansion;
  for (int64_t i = 1; i < blocks; ++i) {
    stage_blocks.push_back(
        std::make_shared<BasicBlock>(inplanes_, planes, 1, nullptr, device));
  }
  return std::make_shared<nn::Sequential>(std::move(stage_blocks));
}

void ResNet::InitializeWeights(uint64_t seed) {
  const auto sd = StateDict();
  std::vector<std::string> keys;
  keys.reserve(sd.size());
  for (const auto &[name, _] : sd) {
    keys.push_back(name);
  }
  std::sort(keys.begin(), keys.end());

  uint32_t offset = 0;
  for (const auto &name : keys) {
    const auto &param = sd.at(name);
    if (param->Dims().size() == 4) {
      std::mt19937 gen(static_cast<uint32_t>(seed) + offset++);
      nn::init::KaimingNormal(param, 0.0f, nn::init::KaimingMode::kFanOut,
                              nn::init::NonLinearityType::kReLU, gen);
    } else if (name == "fc.weight") {
      std::mt19937 gen(static_cast<uint32_t>(seed) + offset++);
      nn::init::KaimingUniform(param, std::sqrt(5.0f),
                               nn::init::KaimingMode::kFanIn,
                               nn::init::NonLinearityType::kLeakyReLU, gen);
    } else if (name == "fc.bias") {
      param->Fill(0.0f);
    }
  }
}

std::vector<std::shared_ptr<Tensor>> ResNet::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = input_tensors[0];

  x = (*modules_["conv1"])({x})[0];
  if (UseVisionFusion()) {
    x = static_cast<nn::BatchNorm2d *>(modules_["bn1"].get())
            ->ForwardWithActivation({x}, 1)[0];
  } else {
    x = (*modules_["bn1"])({x})[0];
    x = (*modules_["relu"])({x})[0];
  }
  if (!cifar_stem_) {
    x = (*modules_["maxpool"])({x})[0];
  }

  x = (*modules_["layer1"])({x})[0];
  x = (*modules_["layer2"])({x})[0];
  x = (*modules_["layer3"])({x})[0];
  x = (*modules_["layer4"])({x})[0];

  x = (*modules_["avgpool"])({x})[0];
  x = x->Flatten(1);
  x = (*modules_["fc"])({x})[0];
  return {x};
}

std::shared_ptr<ResNet> ResNet18(int64_t num_classes, bool cifar_stem,
                                 Device device, uint64_t seed) {
  return std::make_shared<ResNet>(std::array<int64_t, 4>{2, 2, 2, 2},
                                  num_classes, cifar_stem, device, seed);
}

std::shared_ptr<ResNet> ResNet34(int64_t num_classes, bool cifar_stem,
                                 Device device, uint64_t seed) {
  return std::make_shared<ResNet>(std::array<int64_t, 4>{3, 4, 6, 3},
                                  num_classes, cifar_stem, device, seed);
}
}  // namespace infini_train::vision
