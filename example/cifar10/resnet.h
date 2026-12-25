#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::cifar10 {

class BasicBlock : public nn::Module {
 public:
  BasicBlock(int64_t in_planes, int64_t planes, int64_t stride = 1,
             float bn_eps = 1e-5f, float bn_momentum = 0.1f,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

class ResNet18 : public nn::Module {
 public:
  explicit ResNet18(int64_t num_classes = 10, int64_t in_channels = 3,
                    int64_t base_width = 64, float bn_eps = 1e-5f,
                    float bn_momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  void ResetParameters();

 private:
  std::shared_ptr<nn::Module> MakeLayer(int64_t planes, int64_t num_blocks,
                                        int64_t stride, float bn_eps,
                                        float bn_momentum, Device device);

 private:
  int64_t in_planes_ = 64;
};

using ResNet18CIFAR = ResNet18;

}  // namespace infini_train::cifar10
