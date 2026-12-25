#include "example/cifar10/models.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

namespace cifar10 {
namespace {
namespace nn = infini_train::nn;
using Layer = std::shared_ptr<nn::Module>;
using Batch = std::vector<std::shared_ptr<infini_train::Tensor>>;

struct Stage {
  int channels;
  int repeats;
  int stride;
  int expand;
};

std::vector<Stage> ReadStages(const std::filesystem::path &path,
                              const std::string &model) {
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    throw std::runtime_error("Cannot read model specification: " +
                             path.string());
  }
  std::vector<Stage> stages;
  while (std::getline(in, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    std::string name;
    Stage stage{};
    if (!(row >> name >> stage.channels >> stage.repeats >> stage.stride >>
          stage.expand) ||
        stage.channels < 1 || stage.repeats < 1 || stage.expand < 1 ||
        (stage.stride != 1 && stage.stride != 2)) {
      throw std::runtime_error("Invalid CIFAR stage: " + line);
    }
    if (name == model) stages.push_back(stage);
  }
  if (stages.empty())
    throw std::runtime_error("Missing model stages: " + model);
  return stages;
}

Layer Conv(int in, int out, int kernel, int stride, int groups = 1) {
  return std::make_shared<nn::Conv2d>(in, out, kernel, stride, kernel / 2,
                                      groups, false);
}

Layer Sequence(std::vector<Layer> layers) {
  return std::make_shared<nn::Sequential>(std::move(layers));
}

Layer ConvRelu6(int in, int out, int kernel, int stride, int groups = 1) {
  return Sequence({Conv(in, out, kernel, stride, groups),
                   std::make_shared<nn::BatchNorm2d>(out),
                   std::make_shared<nn::ReLU6>()});
}

class BasicBlock final : public nn::Module {
 public:
  BasicBlock(int in, int out, int stride) {
    modules_["conv1"] = Conv(in, out, 3, stride);
    modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["conv2"] = Conv(out, out, 3, 1);
    modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out);
    if (stride != 1 || in != out) {
      modules_["downsample"] = Sequence(
          {Conv(in, out, 1, stride), std::make_shared<nn::BatchNorm2d>(out)});
    }
  }
  Batch Forward(const Batch &inputs) override {
    auto identity = inputs.at(0);
    auto x = (*modules_.at("conv1"))({identity});
    x = (*modules_.at("bn1"))(x);
    x = (*modules_.at("relu"))(x);
    x = (*modules_.at("conv2"))(x);
    x = (*modules_.at("bn2"))(x);
    if (modules_.contains("downsample"))
      identity = (*modules_.at("downsample"))({identity}).at(0);
    return (*modules_.at("relu"))({x.at(0)->Add(identity)});
  }
};

class InvertedResidual final : public nn::Module {
 public:
  InvertedResidual(int in, int out, int stride, int expand)
      : residual_(stride == 1 && in == out) {
    int hidden = in * expand;
    std::vector<Layer> layers;
    if (expand != 1) layers.push_back(ConvRelu6(in, hidden, 1, 1));
    layers.push_back(ConvRelu6(hidden, hidden, 3, stride, hidden));
    layers.push_back(Conv(hidden, out, 1, 1));
    layers.push_back(std::make_shared<nn::BatchNorm2d>(out));
    modules_["conv"] = Sequence(std::move(layers));
  }
  Batch Forward(const Batch &inputs) override {
    auto identity = inputs.at(0);
    auto out = (*modules_.at("conv"))({identity});
    if (residual_) out[0] = out[0]->Add(identity);
    return out;
  }

 private:
  bool residual_;
};

class Classifier final : public nn::Module {
 public:
  Classifier(const std::string &name, const std::vector<Stage> &stages)
      : resnet_(name == "resnet18") {
    modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    if (resnet_) {
      int in = 64;
      modules_["conv1"] = Conv(3, in, 3, 1);
      modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(in);
      modules_["relu"] = std::make_shared<nn::ReLU>();
      for (const Stage &stage : stages) {
        std::vector<Layer> blocks;
        for (int b = 0; b < stage.repeats; ++b) {
          blocks.push_back(std::make_shared<BasicBlock>(in, stage.channels,
                                                        b ? 1 : stage.stride));
          in = stage.channels;
        }
        auto key = "layer" + std::to_string(stage_names_.size() + 1);
        modules_[key] = Sequence(std::move(blocks));
        stage_names_.push_back(key);
      }
      modules_["fc"] = std::make_shared<nn::Linear>(in, 10);
    } else {
      int in = 32;
      std::vector<Layer> layers{ConvRelu6(3, in, 3, 1)};
      for (const Stage &stage : stages) {
        for (int b = 0; b < stage.repeats; ++b) {
          layers.push_back(std::make_shared<InvertedResidual>(
              in, stage.channels, b ? 1 : stage.stride, stage.expand));
          in = stage.channels;
        }
      }
      layers.push_back(ConvRelu6(in, 1280, 1, 1));
      modules_["features"] = Sequence(std::move(layers));
      // Dropout is disabled in this CIFAR configuration. Preserve its key slot.
      modules_["classifier"] =
          Sequence({Sequence({}), std::make_shared<nn::Linear>(1280, 10)});
    }
  }

  Batch Forward(const Batch &inputs) override {
    Batch x = inputs;
    if (resnet_) {
      x = (*modules_.at("conv1"))(x);
      x = (*modules_.at("bn1"))(x);
      x = (*modules_.at("relu"))(x);
      for (const auto &name : stage_names_) x = (*modules_.at(name))(x);
    } else {
      x = (*modules_.at("features"))(x);
    }
    x = (*modules_.at("avgpool"))(x);
    return (*modules_.at(resnet_ ? "fc" : "classifier"))({x.at(0)->Flatten(1)});
  }

 private:
  bool resnet_;
  std::vector<std::string> stage_names_;
};
}  // namespace

std::shared_ptr<infini_train::nn::Module> MakeModel(
    const std::string &name, const std::filesystem::path &spec, uint32_t seed) {
  if (name != "resnet18" && name != "mobilenet_v2")
    throw std::invalid_argument("Unknown CIFAR model: " + name);
  auto model = std::make_shared<Classifier>(name, ReadStages(spec, name));
  std::mt19937 rng(seed);
  for (const auto &[key, tensor] : model->NamedParameters()) {
    auto *data = static_cast<float *>(tensor->DataPtr());
    const auto &dims = tensor->Dims();
    if (dims.size() >= 2) {
      float sd = dims.size() == 4
                     ? std::sqrt(2.f / (dims[0] * dims[2] * dims[3]))
                     : 0.01f;
      std::normal_distribution<float> normal(0.f, sd);
      std::generate_n(data, tensor->NumElements(), [&] { return normal(rng); });
    } else {
      std::fill_n(data, tensor->NumElements(),
                  key.ends_with(".weight") ? 1.f : 0.f);
    }
  }
  return model;
}
}  // namespace cifar10
