#include "example/cifar10/mobilenet_v2.h"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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

using Layers = std::vector<std::shared_ptr<nn::Module>>;

void AppendConvBnRelu6(Layers &layers, int64_t in_channels,
                       int64_t out_channels, int64_t kernel, int64_t stride,
                       int64_t groups) {
  layers.push_back(std::make_shared<nn::Conv2d>(
      in_channels, out_channels, kernel, kernel,
      Conv2dOptions{.stride = stride, .padding = kernel / 2, .groups = groups},
      false));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(out_channels));
  layers.push_back(std::make_shared<nn::ReLU6>());
}

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expansion);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  bool residual_;
};

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expansion)
    : CloneableModule("CifarInvertedResidual"),
      residual_(stride == 1 && in_channels == out_channels) {
  Layers layers;
  const auto expanded = in_channels * expansion;
  if (expansion != 1) {
    AppendConvBnRelu6(layers, in_channels, expanded, 1, 1, 1);
  }
  AppendConvBnRelu6(layers, expanded, expanded, 3, stride, expanded);
  layers.push_back(std::make_shared<nn::Conv2d>(expanded, out_channels, 1, 1,
                                                Conv2dOptions{}, false));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(out_channels));
  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  // Sequential reuses its input vector for intermediate outputs.
  const auto &input = inputs.at(0);
  auto output = (*modules_.at("conv"))({input})[0];
  return {residual_ ? output->Add(input) : output};
}

struct Stage {
  int64_t expansion;
  int64_t channels;
  int64_t blocks;
  int64_t stride;
};

constexpr std::array<Stage, 7> kStages{{
    {1, 16, 1, 1},
    {6, 24, 2, 1},
    {6, 32, 3, 2},
    {6, 64, 4, 2},
    {6, 96, 3, 1},
    {6, 160, 3, 2},
    {6, 320, 1, 1},
}};

}  // namespace

MobileNetV2::MobileNetV2() : CloneableModule("CifarMobileNetV2") {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      3, 32, 3, 3, Conv2dOptions{.padding = 1}, false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(32);
  modules_["relu"] = std::make_shared<nn::ReLU6>();

  Layers features;
  int64_t in_channels = 32;
  for (const auto &[expansion, channels, blocks, stride] : kStages) {
    for (int64_t i = 0; i < blocks; ++i) {
      features.push_back(std::make_shared<InvertedResidual>(
          in_channels, channels, i == 0 ? stride : 1, expansion));
      in_channels = channels;
    }
  }
  AppendConvBnRelu6(features, in_channels, 1280, 1, 1, 1);
  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(1280, 10);
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  CHECK(inputs[0] != nullptr);
  const auto &dims = inputs[0]->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK_EQ(dims[1], 3);
  CHECK_EQ(dims[2], 32);
  CHECK_EQ(dims[3], 32);
  auto output = inputs[0]->Contiguous();
  for (const auto *name : {"conv1", "bn1", "relu", "features", "avgpool"}) {
    output = (*modules_.at(name))({output})[0];
  }
  return (*modules_.at("fc"))({output->Flatten(1)});
}

}  // namespace infini_train::example::cifar10
