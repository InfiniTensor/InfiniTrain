#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::example::cifar10 {

struct ConvSpec {
  int64_t out_channels = 0;
  int64_t kernel_size = 3;
  int64_t stride = 1;
  int64_t padding = 1;
  bool bias = false;
};

struct ResNetStageSpec {
  std::string name;
  int64_t out_channels = 0;
  int64_t blocks = 0;
  int64_t stride = 1;
};

struct ResNet18Config {
  int64_t in_channels = 3;
  int64_t num_classes = 10;
  ConvSpec stem;
  float bn_eps = 1e-5f;
  float bn_momentum = 0.1f;
  std::vector<ResNetStageSpec> stages;
};

struct InvertedResidualSpec {
  int64_t expand_ratio = 1;
  int64_t out_channels = 0;
  int64_t num_blocks = 1;
  int64_t stride = 1;
};

struct MobileNetV2Config {
  int64_t in_channels = 3;
  int64_t num_classes = 10;
  float width_mult = 1.0f;
  int64_t round_nearest = 8;
  ConvSpec stem;
  int64_t last_channel = 1280;
  float bn_eps = 1e-5f;
  float bn_momentum = 0.1f;
  float dropout = 0.0f;
  std::vector<InvertedResidualSpec> inverted_residual_setting;
};

struct DatasetNormConfig {
  int64_t num_classes = 10;
  int64_t in_channels = 3;
  int64_t image_size = 32;
  std::array<float, 3> mean = {0.4914f, 0.4822f, 0.4465f};
  std::array<float, 3> std = {0.2470f, 0.2435f, 0.2616f};
};

struct Cifar10ModelConfigs {
  DatasetNormConfig dataset;
  ResNet18Config resnet18;
  MobileNetV2Config mobilenet_v2;
};

// Resolves the default path to example/cifar10/model_config.json.
std::filesystem::path DefaultModelConfigPath();

// Loads the shared model and dataset configuration from JSON (identical single
// source of truth parsed by example/cifar10/scripts/pytorch_models.py).
Cifar10ModelConfigs LoadModelConfigs(
    const std::filesystem::path &config_path = {});

// Matches torchvision.models._utils._make_divisible.
int64_t MakeDivisible(float value, int64_t divisor, int64_t min_value = -1);

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";

  BasicBlock(int64_t in_planes, int64_t out_planes, int64_t stride,
             float bn_eps, float bn_momentum, std::mt19937 *gen,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

// CIFAR-10 ResNet-18:
// - 3x3 stride-1 stem (no stem MaxPool2d), 4 stages [2, 2, 2, 2] with channels
//   [64, 128, 256, 512] and strides [1, 2, 2, 2], 1x1 Conv+BN projection
//   shortcuts, AdaptiveAvgPool2d(1), Flatten(1), Linear(512, num_classes).
// - State dict keys match torchvision ResNet (`conv1.*`, `bn1.*`,
//   `layer1.0.conv1.*`, `layer2.0.downsample.0.*`, `fc.*`).
class ResNet18 : public nn::CloneableModule<ResNet18> {
 public:
  static constexpr char kType[] = "ResNet18";

  explicit ResNet18(const ResNet18Config &config, uint32_t seed = 42,
                    Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  std::vector<std::string> stage_names_;
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expand_ratio, float bn_eps, float bn_momentum,
                   std::mt19937 *gen, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool use_res_connect_ = false;
};

// CIFAR-10 MobileNetV2:
// - Stem stride is 1 (3x3, p=1) and stage 2 stride is 1 for 32x32 inputs.
// - Classifier omits torchvision's Dropout(0.2) because InfiniTrain has no
//   Dropout operator and deterministic forward/backward alignment is required;
//   the classifier linear layer is registered directly as `classifier.*`.
// - State dict keys (`features.0.0.*`, `features.1.conv.*`, `features.18.*`,
//   `classifier.*`) match example/cifar10/scripts/pytorch_models.py exactly.
class MobileNetV2 : public nn::CloneableModule<MobileNetV2> {
 public:
  static constexpr char kType[] = "MobileNetV2";

  explicit MobileNetV2(const MobileNetV2Config &config, uint32_t seed = 42,
                       Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

// Factory creating ResNet18 ("resnet18") or MobileNetV2 ("mobilenet_v2") from
// shared model_config.json settings.
std::shared_ptr<nn::Module> CreateCifar10Model(
    const std::string &model_name, const Cifar10ModelConfigs &configs,
    uint32_t seed = 42, float width_mult_override = -1.0f,
    Device device = Device());

}  // namespace infini_train::example::cifar10
