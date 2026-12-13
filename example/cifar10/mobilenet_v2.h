#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::vision {
class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                   int64_t expand_ratio, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t stride_ = 1;
  bool use_res_connect_ = false;
};

class MobileNetV2 : public nn::CloneableModule<MobileNetV2> {
 public:
  static constexpr char kType[] = "MobileNetV2";

  MobileNetV2(int64_t num_classes = 10, float width_mult = 1.0f,
              float dropout = 0.2f, bool cifar_stem = true,
              Device device = Device(), uint64_t seed = 42);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void InitializeWeights(uint64_t seed);
};
}  // namespace infini_train::vision
