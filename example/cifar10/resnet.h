#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::vision {
class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";
  static constexpr int64_t kExpansion = 1;

  BasicBlock(int64_t inplanes, int64_t planes, int64_t stride = 1,
             std::shared_ptr<nn::Sequential> downsample = nullptr,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

class ResNet : public nn::CloneableModule<ResNet> {
 public:
  static constexpr char kType[] = "ResNet";

  ResNet(const std::array<int64_t, 4> &layers, int64_t num_classes = 10,
         bool cifar_stem = true, Device device = Device(), uint64_t seed = 42);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  std::shared_ptr<nn::Sequential> MakeLayer(int64_t planes, int64_t blocks,
                                            int64_t stride, Device device);
  void InitializeWeights(uint64_t seed);

  int64_t inplanes_ = 64;
  bool cifar_stem_ = true;
};

std::shared_ptr<ResNet> ResNet18(int64_t num_classes = 10,
                                 bool cifar_stem = true,
                                 Device device = Device(), uint64_t seed = 42);

std::shared_ptr<ResNet> ResNet34(int64_t num_classes = 10,
                                 bool cifar_stem = true,
                                 Device device = Device(), uint64_t seed = 42);
}  // namespace infini_train::vision
