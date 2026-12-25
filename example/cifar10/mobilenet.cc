#include "example/cifar10/mobilenet.h"

#include <stdint.h>

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example {
namespace {
using Layers = std::vector<std::shared_ptr<nn::Module>>;
using Tensors = std::vector<std::shared_ptr<Tensor>>;

void AppendConv(Layers &layers, int64_t input, int64_t output, int64_t kernel,
                int64_t stride, int64_t groups, bool activate, Device device) {
  layers.push_back(std::make_shared<nn::Conv2d>(
      input, output, kernel, stride, kernel / 2, groups, false, device));
  layers.push_back(
      std::make_shared<nn::BatchNorm2d>(output, 1e-5f, 0.1f, true, device));
  if (activate) {
    layers.push_back(std::make_shared<nn::ReLU6>());
  }
}

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int64_t input, int64_t output, int64_t stride,
                   int64_t expansion, Device device)
      : CloneableModule("InvertedResidual"),
        residual_(stride == 1 && input == output) {
    device_ = device;
    const auto hidden = input * expansion;
    Layers layers;
    if (expansion != 1) {
      AppendConv(layers, input, hidden, 1, 1, 1, true, device);
    }
    AppendConv(layers, hidden, hidden, 3, stride, hidden, true, device);
    AppendConv(layers, hidden, output, 1, 1, 1, false, device);
    modules_["path"] = std::make_shared<nn::Sequential>(std::move(layers));
  }

  Tensors Forward(const Tensors &inputs) override {
    auto outputs = (*modules_.at("path"))(inputs);
    if (residual_) {
      outputs.front() = outputs.front()->Add(inputs.front());
    }
    return outputs;
  }

 private:
  bool residual_;
};

struct Stage {
  int64_t expansion;
  int64_t channels;
  int64_t blocks;
  int64_t stride;
};

constexpr std::array<Stage, 7> kStages{{
    {1, 16, 1, 1},
    {6, 24, 2, 2},
    {6, 32, 3, 2},
    {6, 64, 4, 2},
    {6, 96, 3, 1},
    {6, 160, 3, 2},
    {6, 320, 1, 1},
}};
}  // namespace

CIFARMobileNetV2::CIFARMobileNetV2(Device device)
    : CloneableModule("CIFARMobileNetV2") {
  device_ = device;
  Layers layers;
  int64_t channels = 32;
  AppendConv(layers, 3, channels, 3, 1, 1, true, device);
  for (const auto &stage : kStages) {
    for (int64_t block = 0; block < stage.blocks; ++block) {
      layers.push_back(std::make_shared<InvertedResidual>(
          channels, stage.channels, block == 0 ? stage.stride : 1,
          stage.expansion, device));
      channels = stage.channels;
    }
  }
  AppendConv(layers, channels, 1280, 1, 1, 1, true, device);
  layers.push_back(std::make_shared<nn::AdaptiveAvgPool2d>());
  layers.push_back(std::make_shared<nn::Flatten>());
  layers.push_back(std::make_shared<nn::Linear>(1280, 10, true, device));
  modules_["layers"] = std::make_shared<nn::Sequential>(std::move(layers));
}

Tensors CIFARMobileNetV2::Forward(const Tensors &inputs) {
  return (*modules_.at("layers"))(inputs);
}
}  // namespace infini_train::example
