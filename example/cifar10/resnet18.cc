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

const std::array<std::string, 4> kStageNames{"layer1", "layer2", "layer3",
                                             "layer4"};

}  // namespace

CifarResNet18::CifarResNet18() : CloneableModule("CifarResNet18") {
  modules_["conv1"] = MakeConv(3, 64, 3, 1);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(64);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  constexpr std::array<int64_t, 4> kChannels{64, 128, 256, 512};
  int64_t in = 64;
  for (size_t stage = 0; stage < kStageNames.size(); ++stage) {
    const int64_t out = kChannels[stage];
    const int64_t stride = stage == 0 ? 1 : 2;
    std::vector<std::shared_ptr<nn::Module>> blocks{
        std::make_shared<BasicBlock>(in, out, stride),
        std::make_shared<BasicBlock>(out, out, 1)};
    modules_[kStageNames[stage]] =
        std::make_shared<nn::Sequential>(std::move(blocks));
    in = out;
  }
  modules_["avgpool"] =
      std::make_shared<nn::AdaptiveAvgPool2d>(std::make_pair(1, 1));
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(512, 10);
}

Tensors CifarResNet18::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto x = (*modules_.at("conv1"))(inputs);
  x = (*modules_.at("bn1"))(x);
  x = (*modules_.at("relu"))(x);
  for (const auto &name : kStageNames) {
    // Sequential operates on its local vector; it must not overwrite a
    // caller-owned residual input.
    x = (*modules_.at(name))(Tensors{x});
  }
  x = (*modules_.at("avgpool"))(x);
  x = (*modules_.at("flatten"))(x);
  return (*modules_.at("fc"))(x);
}

}  // namespace infini_train::example::cifar10
