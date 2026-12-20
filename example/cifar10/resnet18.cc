#include "example/cifar10/resnet18.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/model_specs.h"

namespace infini_train::example::cifar10 {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

namespace {
std::shared_ptr<nn::Conv2d> MakeConv(int64_t in, int64_t out, int64_t kernel,
                                     int64_t stride) {
  return std::make_shared<nn::Conv2d>(
      in, out, std::make_pair(kernel, kernel), std::make_pair(stride, stride),
      std::make_pair(kernel / 2, kernel / 2), /*bias=*/false);
}

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t in, int64_t out, int64_t stride);
  Tensors Forward(const Tensors &inputs) override;
};

BasicBlock::BasicBlock(int64_t in, int64_t out, int64_t stride)
    : CloneableModule("ResNetBasicBlock") {
  modules_["conv1"] = MakeConv(in, out, 3, stride);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out);
  modules_["conv2"] = MakeConv(out, out, 3, 1);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  if (in != out || stride != 1) {
    std::vector<std::shared_ptr<nn::Module>> layers{
        MakeConv(in, out, 1, stride), std::make_shared<nn::BatchNorm2d>(out)};
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(layers));
  }
}

Tensors BasicBlock::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto x = (*modules_.at("conv1"))(inputs);
  x = (*modules_.at("bn1"))(x);
  x = (*modules_.at("relu"))(x);
  x = (*modules_.at("conv2"))(x);
  x = (*modules_.at("bn2"))(x);
  const auto downsample = modules_.find("downsample");
  const auto shortcut = downsample == modules_.end()
                            ? inputs[0]
                            : (*downsample->second)({inputs[0]})[0];
  return (*modules_.at("relu"))({x[0] + shortcut});
}

}  // namespace

CifarResNet18::CifarResNet18() : CloneableModule("CifarResNet18") {
  modules_["conv1"] = MakeConv(kInputChannels, kResNet18StemChannels, 3, 1);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(kResNet18StemChannels);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  int64_t in = kResNet18StemChannels;
  for (const auto &stage : kResNet18Stages) {
    std::vector<std::shared_ptr<nn::Module>> blocks;
    blocks.reserve(static_cast<size_t>(stage.blocks));
    for (int64_t i = 0; i < stage.blocks; ++i) {
      blocks.push_back(std::make_shared<BasicBlock>(in, stage.out_channels,
                                                    i == 0 ? stage.stride : 1));
      in = stage.out_channels;
    }
    modules_[std::string(stage.name)] =
        std::make_shared<nn::Sequential>(std::move(blocks));
  }
  modules_["avgpool"] =
      std::make_shared<nn::AdaptiveAvgPool2d>(std::make_pair(1, 1));
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(in, kNumClasses);
}

Tensors CifarResNet18::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto x = (*modules_.at("conv1"))(inputs);
  x = (*modules_.at("bn1"))(x);
  x = (*modules_.at("relu"))(x);
  for (const auto &stage : kResNet18Stages) {
    // Sequential operates on its local vector; it must not overwrite a
    // caller-owned residual input.
    x = (*modules_.at(std::string(stage.name)))(Tensors{x});
  }
  x = (*modules_.at("avgpool"))(x);
  x = (*modules_.at("flatten"))(x);
  return (*modules_.at("fc"))(x);
}

}  // namespace infini_train::example::cifar10
