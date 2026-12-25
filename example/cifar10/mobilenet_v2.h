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

class ConvBNReLU6 : public nn::Module {
 public:
  ConvBNReLU6(int64_t in_planes, int64_t out_planes, int64_t kernel_size = 3,
              int64_t stride = 1, int64_t groups = 1, float bn_eps = 1e-5f,
              float bn_momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

class InvertedResidual : public nn::Module {
 public:
  InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                   int64_t expand_ratio, float bn_eps = 1e-5f,
                   float bn_momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool use_res_connect_ = false;
};

class MobileNetV2 : public nn::Module {
 public:
  explicit MobileNetV2(int64_t num_classes = 10, double width_mult = 1.0,
                       int64_t stem_stride = 1, int64_t stage2_stride = 1,
                       float bn_eps = 1e-5f, float bn_momentum = 0.1f,
                       Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  void ResetParameters();
};

using MobileNetV2CIFAR = MobileNetV2;

}  // namespace infini_train::cifar10
