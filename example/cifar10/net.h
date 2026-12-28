#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

// The two networks required by the competition. Their module names and layer
// composition follow torchvision so that a state dict exported from PyTorch
// loads without any key translation.

// torchvision ResNet BasicBlock: two 3x3 convolutions with a projection
// shortcut when the shape changes.
class BasicBlock : public infini_train::nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";

  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>>& input_tensors)
      override;

 private:
  std::shared_ptr<infini_train::nn::Module> conv1_;
  std::shared_ptr<infini_train::nn::Module> bn1_;
  std::shared_ptr<infini_train::nn::Module> conv2_;
  std::shared_ptr<infini_train::nn::Module> bn2_;
  std::shared_ptr<infini_train::nn::Module> relu_;
  // Sequential(conv 1x1, BatchNorm) or null for the identity shortcut.
  std::shared_ptr<infini_train::nn::Module> downsample_;
};

// CIFAR variant of ResNet-18: a 3x3 stride-1 stem over 32x32 inputs, no max
// pooling, four stages of two BasicBlocks, global average pooling and a linear
// classifier.
class ResNet18 : public infini_train::nn::CloneableModule<ResNet18> {
 public:
  static constexpr char kType[] = "ResNet18";

  explicit ResNet18(int64_t num_classes = 10);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>>& input_tensors)
      override;

 private:
  std::shared_ptr<infini_train::nn::Module> conv1_;
  std::shared_ptr<infini_train::nn::Module> bn1_;
  std::shared_ptr<infini_train::nn::Module> relu_;
  std::shared_ptr<infini_train::nn::Module> layer1_;
  std::shared_ptr<infini_train::nn::Module> layer2_;
  std::shared_ptr<infini_train::nn::Module> layer3_;
  std::shared_ptr<infini_train::nn::Module> layer4_;
  std::shared_ptr<infini_train::nn::Module> avgpool_;
  std::shared_ptr<infini_train::nn::Module> flatten_;
  std::shared_ptr<infini_train::nn::Module> fc_;
};

// MobileNetV2 InvertedResidual: optional 1x1 expansion, a 3x3 depthwise
// convolution and a 1x1 projection, each followed by BatchNorm. A residual
// connection is added when the stride is 1 and the channel count is unchanged.
class InvertedResidual
    : public infini_train::nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expand_ratio);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>>& input_tensors)
      override;

 private:
  std::shared_ptr<infini_train::nn::Module> conv_;
  bool use_residual_ = false;
};

// MobileNetV2 with width_mult = 1.0, as required by the acceptance profile.
class MobileNetV2 : public infini_train::nn::CloneableModule<MobileNetV2> {
 public:
  static constexpr char kType[] = "MobileNetV2";

  explicit MobileNetV2(int64_t num_classes = 10);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>>& input_tensors)
      override;

 private:
  std::shared_ptr<infini_train::nn::Module> features_;
  std::shared_ptr<infini_train::nn::Module> avgpool_;
  std::shared_ptr<infini_train::nn::Module> flatten_;
  std::shared_ptr<infini_train::nn::Module> classifier_;
};
