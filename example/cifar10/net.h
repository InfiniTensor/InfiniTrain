#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::vision {

struct ResNetStageConfig {
  int64_t out_channels = 64;
  int64_t num_blocks = 2;
  int64_t stride = 1;
};

struct CifarResNet18Config {
  int64_t num_classes = 10;
  int64_t in_channels = 3;
  int64_t stem_out_channels = 64;
  int64_t stem_kernel_size = 3;
  int64_t stem_stride = 1;
  int64_t stem_padding = 1;
  std::vector<ResNetStageConfig> stages = {
      {.out_channels = 64, .num_blocks = 2, .stride = 1},
      {.out_channels = 128, .num_blocks = 2, .stride = 2},
      {.out_channels = 256, .num_blocks = 2, .stride = 2},
      {.out_channels = 512, .num_blocks = 2, .stride = 2},
  };
  double bn_eps = 1e-5;
  float bn_momentum = 0.1f;
};

struct InvertedResidualSetting {
  int64_t expand_ratio = 6;
  int64_t out_channels = 24;
  int64_t num_blocks = 1;
  int64_t stride = 1;
};

struct CifarMobileNetV2Config {
  int64_t num_classes = 10;
  int64_t in_channels = 3;
  int64_t stem_out_channels = 32;
  int64_t stem_kernel_size = 3;
  int64_t stem_stride = 1;
  float width_mult = 1.0f;
  int64_t round_nearest = 8;
  int64_t last_channel = 1280;
  std::vector<InvertedResidualSetting> inverted_residual_setting = {
      {.expand_ratio = 1, .out_channels = 16, .num_blocks = 1, .stride = 1},
      {.expand_ratio = 6, .out_channels = 24, .num_blocks = 2, .stride = 1},
      {.expand_ratio = 6, .out_channels = 32, .num_blocks = 3, .stride = 2},
      {.expand_ratio = 6, .out_channels = 64, .num_blocks = 4, .stride = 2},
      {.expand_ratio = 6, .out_channels = 96, .num_blocks = 3, .stride = 1},
      {.expand_ratio = 6, .out_channels = 160, .num_blocks = 3, .stride = 2},
      {.expand_ratio = 6, .out_channels = 320, .num_blocks = 1, .stride = 1},
  };
  double bn_eps = 1e-5;
  float bn_momentum = 0.1f;
};

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";
  static constexpr int64_t kExpansion = 1;

  BasicBlock(int64_t in_planes, int64_t planes, int64_t stride = 1,
             double bn_eps = 1e-5, float bn_momentum = 0.1f,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

class CifarResNet18 : public nn::CloneableModule<CifarResNet18> {
 public:
  static constexpr char kType[] = "CifarResNet18";

  explicit CifarResNet18(const CifarResNet18Config &config = {},
                         Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  std::shared_ptr<nn::Module> MakeStage(const ResNetStageConfig &stage,
                                        double bn_eps, float bn_momentum,
                                        Device device);
  void InitWeights();

  int64_t in_planes_ = 64;
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                   int64_t expand_ratio, double bn_eps = 1e-5,
                   float bn_momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool use_res_connect_ = false;
};

class CifarMobileNetV2 : public nn::CloneableModule<CifarMobileNetV2> {
 public:
  static constexpr char kType[] = "CifarMobileNetV2";

  explicit CifarMobileNetV2(const CifarMobileNetV2Config &config = {},
                            Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void InitWeights();
};

std::shared_ptr<nn::Module> CreateVisionModel(const std::string &model_name,
                                              int64_t num_classes = 10,
                                              Device device = Device());

}  // namespace infini_train::vision
