#include "example/cifar10/models.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/batch_norm2d.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
using TensorList = std::vector<std::shared_ptr<Tensor>>;
using LayerList = std::vector<std::shared_ptr<nn::Module>>;

// Numbered modules match torch.nn.Sequential keys. Unlike the current
// nn::Sequential implementation, this does not mutate the input vector.
class Series : public nn::CloneableModule<Series> {
 public:
  explicit Series(LayerList layers) : CloneableModule("Sequential") {
    for (size_t i = 0; i < layers.size(); ++i) {
      modules_[std::to_string(i)] = std::move(layers[i]);
    }
  }

  TensorList Forward(const TensorList &inputs) override {
    auto result = inputs;
    for (size_t i = 0; i < modules_.size(); ++i) {
      result = (*modules_.at(std::to_string(i)))(result);
    }
    return result;
  }
};

class Identity : public nn::CloneableModule<Identity> {
 public:
  Identity() : CloneableModule("Identity") {}
  TensorList Forward(const TensorList &inputs) override { return inputs; }
};

std::shared_ptr<nn::Module> Conv(int64_t in_channels, int64_t out_channels,
                                 int64_t kernel, int64_t stride = 1,
                                 int64_t padding = 0, int64_t groups = 1) {
  return std::make_shared<nn::Conv2d>(in_channels, out_channels, kernel, stride,
                                      padding, groups, false);
}

std::shared_ptr<nn::Module> ConvNormRelu6(int64_t in_channels,
                                          int64_t out_channels, int64_t kernel,
                                          int64_t stride = 1,
                                          int64_t groups = 1) {
  LayerList layers;
  layers.push_back(
      Conv(in_channels, out_channels, kernel, stride, kernel / 2, groups));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(out_channels));
  layers.push_back(std::make_shared<nn::ReLU6>());
  return std::make_shared<Series>(std::move(layers));
}

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride)
      : CloneableModule("BasicBlock") {
    modules_["conv1"] = Conv(in_channels, out_channels, 3, stride, 1);
    modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out_channels);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["conv2"] = Conv(out_channels, out_channels, 3, 1, 1);
    modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out_channels);
    if (stride != 1 || in_channels != out_channels) {
      LayerList downsample;
      downsample.push_back(Conv(in_channels, out_channels, 1, stride));
      downsample.push_back(std::make_shared<nn::BatchNorm2d>(out_channels));
      modules_["downsample"] = std::make_shared<Series>(std::move(downsample));
    }
  }

  TensorList Forward(const TensorList &inputs) override {
    CHECK_EQ(inputs.size(), 1);
    auto identity = inputs[0];
    auto x = (*modules_.at("conv1"))(inputs);
    x = (*modules_.at("bn1"))(x);
    x = (*modules_.at("relu"))(x);
    x = (*modules_.at("conv2"))(x);
    x = (*modules_.at("bn2"))(x);
    if (modules_.contains("downsample")) {
      identity = (*modules_.at("downsample"))(inputs)[0];
    }
    return (*modules_.at("relu"))({x[0]->Add(identity)});
  }
};

std::shared_ptr<nn::Module> ResNetStage(int64_t in_channels,
                                        int64_t out_channels, int64_t stride) {
  LayerList blocks;
  blocks.push_back(
      std::make_shared<BasicBlock>(in_channels, out_channels, stride));
  blocks.push_back(std::make_shared<BasicBlock>(out_channels, out_channels, 1));
  return std::make_shared<Series>(std::move(blocks));
}

class ResNet18 : public nn::CloneableModule<ResNet18> {
 public:
  ResNet18() : CloneableModule("CifarResNet18") {
    modules_["conv1"] = Conv(3, 64, 3, 1, 1);
    modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(64);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["layer1"] = ResNetStage(64, 64, 1);
    modules_["layer2"] = ResNetStage(64, 128, 2);
    modules_["layer3"] = ResNetStage(128, 256, 2);
    modules_["layer4"] = ResNetStage(256, 512, 2);
    modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    modules_["fc"] = std::make_shared<nn::Linear>(512, 10);
  }

  TensorList Forward(const TensorList &inputs) override {
    CHECK_EQ(inputs.size(), 1);
    auto x = (*modules_.at("conv1"))(inputs);
    x = (*modules_.at("bn1"))(x);
    x = (*modules_.at("relu"))(x);
    x = (*modules_.at("layer1"))(x);
    x = (*modules_.at("layer2"))(x);
    x = (*modules_.at("layer3"))(x);
    x = (*modules_.at("layer4"))(x);
    x = (*modules_.at("avgpool"))(x);
    return (*modules_.at("fc"))({x[0]->Flatten(1)});
  }
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int64_t in_channels, int64_t out_channels, int64_t stride,
                   int64_t expansion)
      : CloneableModule("InvertedResidual"),
        residual_(stride == 1 && in_channels == out_channels) {
    const auto hidden = in_channels * expansion;
    LayerList layers;
    if (expansion != 1) {
      layers.push_back(ConvNormRelu6(in_channels, hidden, 1));
    }
    layers.push_back(ConvNormRelu6(hidden, hidden, 3, stride, hidden));
    layers.push_back(Conv(hidden, out_channels, 1));
    layers.push_back(std::make_shared<nn::BatchNorm2d>(out_channels));
    modules_["conv"] = std::make_shared<Series>(std::move(layers));
  }

  TensorList Forward(const TensorList &inputs) override {
    CHECK_EQ(inputs.size(), 1);
    auto result = (*modules_.at("conv"))(inputs);
    if (residual_) {
      result[0] = inputs[0]->Add(result[0]);
    }
    return result;
  }

 private:
  bool residual_;
};

struct MobileStage {
  int64_t expansion;
  int64_t channels;
  int64_t repeats;
  int64_t stride;
};

class MobileNetV2 : public nn::CloneableModule<MobileNetV2> {
 public:
  MobileNetV2() : CloneableModule("CifarMobileNetV2") {
    // torchvision stages (t, c, n, s), with the CIFAR stem stride changed to 1.
    constexpr std::array<MobileStage, 7> kStages{{
        {1, 16, 1, 1},
        {6, 24, 2, 2},
        {6, 32, 3, 2},
        {6, 64, 4, 2},
        {6, 96, 3, 1},
        {6, 160, 3, 2},
        {6, 320, 1, 1},
    }};
    LayerList features;
    features.push_back(ConvNormRelu6(3, 32, 3, 1));
    int64_t channels = 32;
    for (const auto &stage : kStages) {
      for (int64_t i = 0; i < stage.repeats; ++i) {
        features.push_back(std::make_shared<InvertedResidual>(
            channels, stage.channels, i == 0 ? stage.stride : 1,
            stage.expansion));
        channels = stage.channels;
      }
    }
    features.push_back(ConvNormRelu6(channels, 1280, 1));
    modules_["features"] = std::make_shared<Series>(std::move(features));
    modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    LayerList classifier;
    // Both runtimes omit dropout, retaining torchvision's classifier.1 keys.
    classifier.push_back(std::make_shared<Identity>());
    classifier.push_back(std::make_shared<nn::Linear>(1280, 10));
    modules_["classifier"] = std::make_shared<Series>(std::move(classifier));
  }

  TensorList Forward(const TensorList &inputs) override {
    CHECK_EQ(inputs.size(), 1);
    auto x = (*modules_.at("features"))(inputs);
    x = (*modules_.at("avgpool"))(x);
    return (*modules_.at("classifier"))({x[0]->Flatten(1)});
  }
};

// Both torchvision models use Kaiming normal fan_out for Conv2d and BN
// (weight, bias, mean, variance, count) = (1, 0, 0, 1, 0). ResNet's Linear
// uses uniform +/- 1/sqrt(fan_in); MobileNet's uses normal std 0.01 and zero
// bias. Overwrite constructor initialization in sorted key order with our own
// generator so the result depends on seed, not global initializer state.
void Initialize(const std::shared_ptr<nn::Module> &model, std::string_view name,
                uint64_t seed) {
  const auto unordered_state = model->StateDict();
  const std::map<std::string, std::shared_ptr<Tensor>> state(
      unordered_state.begin(), unordered_state.end());
  std::mt19937_64 generator(seed);
  for (const auto &[key, tensor] : state) {
    if (tensor->Dtype() == DataType::kINT64) {
      std::memset(tensor->DataPtr(), 0, tensor->SizeInBytes());
      continue;
    }
    CHECK(tensor->Dtype() == DataType::kFLOAT32);
    auto *data = static_cast<float *>(tensor->DataPtr());
    const auto &shape = tensor->Dims();
    if (shape.size() == 4) {
      const auto fan_out = shape[0] * shape[2] * shape[3];
      std::normal_distribution<float> distribution(0.0f,
                                                   std::sqrt(2.0f / fan_out));
      std::generate_n(data, tensor->NumElements(),
                      [&] { return distribution(generator); });
    } else if (shape.size() == 2) {
      if (name == "mobilenet_v2") {
        std::normal_distribution<float> distribution(0.0f, 0.01f);
        std::generate_n(data, tensor->NumElements(),
                        [&] { return distribution(generator); });
      } else {
        const float bound = 1.0f / std::sqrt(static_cast<float>(shape[1]));
        std::uniform_real_distribution<float> distribution(-bound, bound);
        std::generate_n(data, tensor->NumElements(),
                        [&] { return distribution(generator); });
      }
    } else if (key == "fc.bias") {
      const float bound = 1.0f / std::sqrt(512.0f);
      std::uniform_real_distribution<float> distribution(-bound, bound);
      std::generate_n(data, tensor->NumElements(),
                      [&] { return distribution(generator); });
    } else {
      const bool one = key.ends_with(".running_var") ||
                       (shape.size() == 1 && key.ends_with(".weight"));
      std::fill_n(data, tensor->NumElements(), one ? 1.0f : 0.0f);
    }
  }
}
}  // namespace

std::shared_ptr<nn::Module> MakeModel(std::string_view name, uint64_t seed) {
  std::shared_ptr<nn::Module> model;
  if (name == "resnet18") {
    model = std::make_shared<ResNet18>();
  } else if (name == "mobilenet_v2") {
    model = std::make_shared<MobileNetV2>();
  } else {
    throw std::invalid_argument("Unknown CIFAR-10 model: " + std::string(name));
  }
  Initialize(model, name, seed);
  return model;
}

}  // namespace infini_train::cifar10
