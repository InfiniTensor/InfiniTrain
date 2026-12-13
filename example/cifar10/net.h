#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::example::cifar10 {
struct ResNetConfig {
  int64_t num_classes = 10;
  float eps = 1e-5f;
  float momentum = 0.1f;
  std::array<int64_t, 4> channels{64, 128, 256, 512};
  std::array<int64_t, 4> blocks{2, 2, 2, 2};
};

ResNetConfig ReadResNetConfig(const std::string &path);

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride,
             float eps, float momentum);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

class ResNet18 : public nn::CloneableModule<ResNet18> {
 public:
  explicit ResNet18(const ResNetConfig &config = {}, uint32_t seed = 42);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

class InvertedResidual : public nn::Module {
 public:
  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expand_ratio, float eps = 1e-5f,
                   float momentum = 0.1f);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  bool use_residual_;
  std::vector<std::string> layer_order_;
};

class MobileNetV2 : public nn::Module {
 public:
  explicit MobileNetV2(int64_t num_classes = 10,
                       bool mobilenet_cifar_stem = false);
  void InitializeWeights(uint32_t seed = 42);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  std::vector<std::string> feature_order_;
  int64_t last_channel_ = 1280;
};
}  // namespace infini_train::example::cifar10
