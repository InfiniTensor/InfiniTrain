#include "example/cifar10/mobilenetv2.h"

#include <array>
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
                                     int64_t stride, int64_t groups = 1) {
  return std::make_shared<nn::Conv2d>(
      in, out, std::make_pair(kernel, kernel), std::make_pair(stride, stride),
      std::make_pair(kernel / 2, kernel / 2), /*bias=*/false, groups);
}

using Layers = std::vector<std::shared_ptr<nn::Module>>;

void AddConvBN(Layers &layers, int64_t in, int64_t out, int64_t kernel,
               int64_t stride, int64_t groups, bool activate) {
  layers.push_back(MakeConv(in, out, kernel, stride, groups));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(out));
  if (activate) layers.push_back(std::make_shared<nn::ReLU6>());
}

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int64_t in, int64_t out, int64_t expansion, int64_t stride);
  Tensors Forward(const Tensors &inputs) override;

 private:
  bool residual_;
};

InvertedResidual::InvertedResidual(int64_t in, int64_t out, int64_t expansion,
                                   int64_t stride)
    : CloneableModule("InvertedResidual"), residual_(in == out && stride == 1) {
  Layers layers;
  const auto hidden = in * expansion;
  if (expansion != 1) AddConvBN(layers, in, hidden, 1, 1, 1, true);
  AddConvBN(layers, hidden, hidden, 3, stride, hidden, true);
  AddConvBN(layers, hidden, out, 1, 1, 1, false);
  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

Tensors InvertedResidual::Forward(const Tensors &inputs) {
  auto output = (*modules_.at("conv"))(Tensors{inputs});
  if (residual_) output[0] = output[0] + inputs[0];
  return output;
}
}  // namespace

CifarMobileNetV2::CifarMobileNetV2() : CloneableModule("CifarMobileNetV2") {
  Layers layers;
  AddConvBN(layers, kInputChannels, kMobileNetV2StemChannels, 3, 1, 1, true);
  int64_t in = kMobileNetV2StemChannels;
  for (const auto &stage : kMobileNetV2Stages) {
    for (int64_t i = 0; i < stage.blocks; ++i) {
      layers.push_back(std::make_shared<InvertedResidual>(
          in, stage.out_channels, stage.expansion, i == 0 ? stage.stride : 1));
      in = stage.out_channels;
    }
  }
  AddConvBN(layers, in, kMobileNetV2LastChannels, 1, 1, 1, true);
  modules_["features"] = std::make_shared<nn::Sequential>(std::move(layers));
  modules_["avgpool"] =
      std::make_shared<nn::AdaptiveAvgPool2d>(std::make_pair(1, 1));
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);
  modules_["fc"] =
      std::make_shared<nn::Linear>(kMobileNetV2LastChannels, kNumClasses);
}

Tensors CifarMobileNetV2::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto features = (*modules_.at("features"))(Tensors{inputs});
  features = (*modules_.at("avgpool"))(features);
  features = (*modules_.at("flatten"))(features);
  return (*modules_.at("fc"))(features);
}

}  // namespace infini_train::example::cifar10
