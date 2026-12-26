#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::vision {

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";

  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride = 1,
             float bn_eps = 1e-5f, float bn_momentum = 0.1f);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

class CifarResNet18 : public nn::CloneableModule<CifarResNet18> {
 public:
  static constexpr char kType[] = "CifarResNet18";

  explicit CifarResNet18(int64_t num_classes = 10, float bn_eps = 1e-5f,
                         float bn_momentum = 0.1f, uint32_t init_seed = 42);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  std::shared_ptr<nn::Module> MakeLayer(int64_t &in_channels,
                                        int64_t out_channels,
                                        int64_t num_blocks, int64_t stride,
                                        float bn_eps, float bn_momentum);
  void InitWeights(uint32_t seed);
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expand_ratio, float bn_eps = 1e-5f,
                   float bn_momentum = 0.1f);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool use_res_connect_ = false;
};

class CifarMobileNetV2 : public nn::CloneableModule<CifarMobileNetV2> {
 public:
  static constexpr char kType[] = "CifarMobileNetV2";

  explicit CifarMobileNetV2(int64_t num_classes = 10, float width_mult = 1.0f,
                            float bn_eps = 1e-5f, float bn_momentum = 0.1f,
                            uint32_t init_seed = 42);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void InitWeights(uint32_t seed);
};

std::shared_ptr<nn::Module> BuildCifarModel(const std::string &model_name,
                                            int64_t num_classes = 10,
                                            float width_mult = 1.0f,
                                            uint32_t init_seed = 42);

}  // namespace infini_train::vision
