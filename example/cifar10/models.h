#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
// Applies torchvision-style initialisation to a freshly built model. Must run
// after construction because it walks the module tree by name.
void InitModelParameters(Module &model, bool zero_init_bn2);

class BasicBlock : public CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";

  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_shortcut_ = false;
};

class ResNet18 : public CloneableModule<ResNet18> {
 public:
  static constexpr char kType[] = "ResNet18";

  explicit ResNet18(int64_t num_classes = 10, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

class InvertedResidual : public CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expand_ratio, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_residual_ = false;
};

class MobileNetV2 : public CloneableModule<MobileNetV2> {
 public:
  static constexpr char kType[] = "MobileNetV2";

  explicit MobileNetV2(int64_t num_classes = 10, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};
}  // namespace infini_train::nn
