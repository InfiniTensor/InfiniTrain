#include "example/cifar10/resnet18.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/conv2d_options.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
namespace {

constexpr int64_t kClasses = 10;
constexpr std::array<int64_t, 4> kChannels{64, 128, 256, 512};
constexpr std::array<int64_t, 4> kFirstStrides{1, 2, 2, 2};
constexpr std::array<const char *, 4> kStages{"layer1", "layer2", "layer3",
                                               "layer4"};

std::shared_ptr<Tensor> Run(const std::shared_ptr<nn::Module> &module,
                             const std::shared_ptr<Tensor> &input) {
  return (*module)({input})[0];
}

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride)
    : CloneableModule("CifarBasicBlock") {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      in_channels, out_channels, 3, 3,
      Conv2dOptions{.stride = stride, .padding = 1}, false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out_channels);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(
      out_channels, out_channels, 3, 3, Conv2dOptions{.padding = 1}, false);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out_channels);
  if (stride != 1 || in_channels != out_channels) {
    modules_["downsample"] = std::make_shared<nn::Sequential>(
        std::vector<std::shared_ptr<nn::Module>>{
            std::make_shared<nn::Conv2d>(in_channels, out_channels, 1, 1,
                                           Conv2dOptions{.stride = stride},
                                           false),
            std::make_shared<nn::BatchNorm2d>(out_channels)});
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  auto output = Run(modules_.at("conv1"), input);
  output = Run(modules_.at("bn1"), output);
  output = Run(modules_.at("relu"), output);
  output = Run(modules_.at("conv2"), output);
  output = Run(modules_.at("bn2"), output);

  const auto projection = modules_.find("downsample");
  auto shortcut = projection == modules_.end()
                      ? input
                      : Run(projection->second, input);
  return {Run(modules_.at("relu"), output->Add(shortcut))};
}

}  // namespace

ResNet18::ResNet18() : CloneableModule("CifarResNet18") {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      3, kChannels[0], 3, 3, Conv2dOptions{.padding = 1}, false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(kChannels[0]);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  auto in_channels = kChannels[0];
  for (std::size_t i = 0; i < kStages.size(); ++i) {
    const auto channels = kChannels[i];
    modules_[kStages[i]] = std::make_shared<nn::Sequential>(
        std::vector<std::shared_ptr<nn::Module>>{
            std::make_shared<BasicBlock>(in_channels, channels,
                                         kFirstStrides[i]),
            std::make_shared<BasicBlock>(channels, channels, 1)});
    in_channels = channels;
  }

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(in_channels, kClasses);
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  CHECK(inputs[0] != nullptr);
  const auto &dims = inputs[0]->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK_EQ(dims[1], 3);
  CHECK_EQ(dims[2], 32);
  CHECK_EQ(dims[3], 32);
  auto output = Run(modules_.at("conv1"), inputs[0]->Contiguous());
  output = Run(modules_.at("bn1"), output);
  output = Run(modules_.at("relu"), output);
  for (const auto *stage : kStages) {
    output = Run(modules_.at(stage), output);
  }
  output = Run(modules_.at("avgpool"), output);
  return {Run(modules_.at("fc"), output->Flatten(1))};
}

}  // namespace infini_train::example::cifar10
