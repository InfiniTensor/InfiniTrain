#include "example/cifar10/net.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

using infini_train::Tensor;
using infini_train::nn::AdaptiveAvgPool2d;
using infini_train::nn::BatchNorm2d;
using infini_train::nn::Conv2d;
using infini_train::nn::Flatten;
using infini_train::nn::Linear;
using infini_train::nn::Module;
using infini_train::nn::ReLU;
using infini_train::nn::ReLU6;
using infini_train::nn::Sequential;

namespace {

struct ResNetStageConfig {
  int64_t out_channels = 0;
  int64_t blocks = 0;
  int64_t stride = 1;
};

struct ResNet18Config {
  int64_t stem_in_channels = 3;
  int64_t stem_out_channels = 64;
  int64_t stem_kernel_size = 3;
  int64_t stem_stride = 1;
  int64_t stem_padding = 1;
  bool zero_init_residual = true;
  std::vector<ResNetStageConfig> stages = {
      {64, 2, 1},
      {128, 2, 2},
      {256, 2, 2},
      {512, 2, 2},
  };
};

struct MobileNetBlockConfig {
  int64_t expand_ratio = 1;
  int64_t out_channels = 16;
  int64_t repeats = 1;
  int64_t stride = 1;
};

struct MobileNetV2Config {
  int64_t stem_in_channels = 3;
  int64_t stem_out_channels = 32;
  int64_t stem_stride = 2;
  int64_t last_channel = 1280;
  float relu6_bn_scale = 0.25f;
  float relu6_bn_bias = 0.5f;
  float residual_bn_scale = 0.01f;
  float head_bn_bias = 0.25f;
  std::vector<MobileNetBlockConfig> inverted_residual_setting = {
      {1, 16, 1, 1}, {6, 24, 2, 2},  {6, 32, 3, 2},  {6, 64, 4, 2},
      {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1},
  };
};

struct SharedModelConfigs {
  ResNet18Config resnet18;
  MobileNetV2Config mobilenetv2;
};

std::string ReadSharedConfigJson() {
  const std::filesystem::path candidates[] = {
      std::filesystem::path("example/cifar10/model_config.json"),
      std::filesystem::path(__FILE__).parent_path() / "model_config.json",
  };
  for (const auto &path : candidates) {
    std::ifstream ifs(path);
    if (ifs.is_open()) {
      return std::string((std::istreambuf_iterator<char>(ifs)),
                         std::istreambuf_iterator<char>());
    }
  }
  return {};
}

// Extracts the substring enclosed by matching `open`/`close` delimiters
// starting after `"key"`.
std::string_view ExtractSection(std::string_view text, std::string_view key,
                                char open, char close) {
  const std::string token = "\"" + std::string(key) + "\"";
  const size_t key_pos = text.find(token);
  if (key_pos == std::string_view::npos) {
    return {};
  }
  const size_t start = text.find(open, key_pos + token.size());
  if (start == std::string_view::npos) {
    return {};
  }
  int depth = 0;
  for (size_t i = start; i < text.size(); ++i) {
    if (text[i] == open) {
      ++depth;
    } else if (text[i] == close) {
      --depth;
      if (depth == 0) {
        return text.substr(start, i - start + 1);
      }
    }
  }
  return {};
}

template <typename T>
bool ParseNumberField(std::string_view section, std::string_view key, T *out) {
  const std::string token = "\"" + std::string(key) + "\"";
  const size_t pos = section.find(token);
  if (pos == std::string_view::npos) {
    return false;
  }
  const size_t colon = section.find(':', pos + token.size());
  if (colon == std::string_view::npos) {
    return false;
  }
  size_t i = colon + 1;
  while (i < section.size() &&
         std::isspace(static_cast<unsigned char>(section[i]))) {
    ++i;
  }
  char *end = nullptr;
  T val;
  if constexpr (std::is_floating_point<T>::value) {
    val = std::strtof(section.data() + i, &end);
  } else {
    val = std::strtoll(section.data() + i, &end, 10);
  }
  if (end == section.data() + i) {
    return false;
  }
  *out = val;
  return true;
}

bool ParseBoolField(std::string_view section, std::string_view key, bool *out) {
  const std::string token = "\"" + std::string(key) + "\"";
  const size_t pos = section.find(token);
  if (pos == std::string_view::npos) {
    return false;
  }
  const size_t colon = section.find(':', pos + token.size());
  if (colon == std::string_view::npos) {
    return false;
  }
  size_t i = colon + 1;
  while (i < section.size() &&
         std::isspace(static_cast<unsigned char>(section[i]))) {
    ++i;
  }
  if (section.substr(i, 4) == "true") {
    *out = true;
    return true;
  }
  if (section.substr(i, 5) == "false") {
    *out = false;
    return true;
  }
  return false;
}

const SharedModelConfigs &GetSharedModelConfigs() {
  static const SharedModelConfigs configs = []() {
    SharedModelConfigs cfg;
    const std::string json = ReadSharedConfigJson();
    if (json.empty()) {
      return cfg;
    }

    const auto rn = ExtractSection(json, "resnet18", '{', '}');
    if (!rn.empty()) {
      ParseNumberField(rn, "stem_in_channels", &cfg.resnet18.stem_in_channels);
      ParseNumberField(rn, "stem_out_channels",
                       &cfg.resnet18.stem_out_channels);
      ParseNumberField(rn, "stem_kernel_size", &cfg.resnet18.stem_kernel_size);
      ParseNumberField(rn, "stem_stride", &cfg.resnet18.stem_stride);
      ParseNumberField(rn, "stem_padding", &cfg.resnet18.stem_padding);
      ParseBoolField(rn, "zero_init_residual",
                     &cfg.resnet18.zero_init_residual);
      const auto stages_arr = ExtractSection(rn, "stages", '[', ']');
      if (!stages_arr.empty()) {
        std::vector<ResNetStageConfig> parsed_stages;
        size_t pos = 0;
        while ((pos = stages_arr.find('{', pos)) != std::string_view::npos) {
          const size_t end = stages_arr.find('}', pos);
          if (end == std::string_view::npos) {
            break;
          }
          const auto obj = stages_arr.substr(pos, end - pos + 1);
          ResNetStageConfig stage;
          if (ParseNumberField(obj, "out_channels", &stage.out_channels) &&
              ParseNumberField(obj, "blocks", &stage.blocks) &&
              ParseNumberField(obj, "stride", &stage.stride)) {
            parsed_stages.push_back(stage);
          }
          pos = end + 1;
        }
        if (parsed_stages.size() == 4) {
          cfg.resnet18.stages = std::move(parsed_stages);
        }
      }
    }

    const auto mv2 = ExtractSection(json, "mobilenetv2", '{', '}');
    if (!mv2.empty()) {
      ParseNumberField(mv2, "stem_in_channels",
                       &cfg.mobilenetv2.stem_in_channels);
      ParseNumberField(mv2, "stem_out_channels",
                       &cfg.mobilenetv2.stem_out_channels);
      ParseNumberField(mv2, "stem_stride", &cfg.mobilenetv2.stem_stride);
      ParseNumberField(mv2, "last_channel", &cfg.mobilenetv2.last_channel);
      ParseNumberField(mv2, "relu6_bn_scale", &cfg.mobilenetv2.relu6_bn_scale);
      ParseNumberField(mv2, "relu6_bn_bias", &cfg.mobilenetv2.relu6_bn_bias);
      ParseNumberField(mv2, "head_bn_bias", &cfg.mobilenetv2.head_bn_bias);
      ParseNumberField(mv2, "residual_bn_scale",
                       &cfg.mobilenetv2.residual_bn_scale);
      const auto setting =
          ExtractSection(mv2, "inverted_residual_setting", '[', ']');
      if (!setting.empty()) {
        std::vector<MobileNetBlockConfig> parsed_blocks;
        size_t pos = 1;  // skip outer '['
        while ((pos = setting.find('[', pos)) != std::string_view::npos) {
          const size_t end = setting.find(']', pos);
          if (end == std::string_view::npos) {
            break;
          }
          const auto row = setting.substr(pos + 1, end - pos - 1);
          std::vector<int64_t> nums;
          size_t cur = 0;
          while (cur < row.size()) {
            while (cur < row.size() &&
                   (std::isspace(static_cast<unsigned char>(row[cur])) ||
                    row[cur] == ',')) {
              ++cur;
            }
            if (cur >= row.size()) {
              break;
            }
            char *next = nullptr;
            const long long v = std::strtoll(row.data() + cur, &next, 10);
            if (next == row.data() + cur) {
              break;
            }
            nums.push_back(static_cast<int64_t>(v));
            cur = static_cast<size_t>(next - row.data());
          }
          if (nums.size() == 4) {
            parsed_blocks.push_back({nums[0], nums[1], nums[2], nums[3]});
          }
          pos = end + 1;
        }
        if (!parsed_blocks.empty()) {
          cfg.mobilenetv2.inverted_residual_setting = std::move(parsed_blocks);
        }
      }
    }
    return cfg;
  }();
  return configs;
}

class Identity : public infini_train::nn::CloneableModule<Identity> {
 public:
  static constexpr char kType[] = "Identity";
  Identity() : CloneableModule(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return input_tensors;
  }
};

std::shared_ptr<Module> MakeConv(int64_t in_channels, int64_t out_channels,
                                 int64_t kernel_size, int64_t stride,
                                 int64_t padding, int64_t groups) {
  return std::make_shared<Conv2d>(in_channels, out_channels, kernel_size,
                                  stride, padding, 1, /*bias=*/false, groups);
}

std::vector<std::shared_ptr<Module>> MakeSequentialLayers(
    std::initializer_list<std::shared_ptr<Module>> layers) {
  return std::vector<std::shared_ptr<Module>>(layers);
}

}  // namespace

// ---------------------------------------------------------------- BasicBlock

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride) {
  conv1_ = MakeConv(in_channels, out_channels, 3, stride, 1, 1);
  bn1_ = std::make_shared<BatchNorm2d>(out_channels);
  conv2_ = MakeConv(out_channels, out_channels, 3, 1, 1, 1);
  bn2_ = std::make_shared<BatchNorm2d>(out_channels);
  relu_ = std::make_shared<ReLU>();
  modules_["conv1"] = conv1_;
  modules_["bn1"] = bn1_;
  modules_["conv2"] = conv2_;
  modules_["bn2"] = bn2_;
  modules_["relu"] = relu_;

  if (stride != 1 || in_channels != out_channels) {
    downsample_ =
        std::make_shared<Sequential>(std::vector<std::shared_ptr<Module>>{
            MakeConv(in_channels, out_channels, 1, stride, 0, 1),
            std::make_shared<BatchNorm2d>(out_channels)});
    modules_["downsample"] = downsample_;
  }

  // torchvision zero-initialises the last BatchNorm of every block so that each
  // block starts as an identity mapping.
  if (GetSharedModelConfigs().resnet18.zero_init_residual) {
    infini_train::nn::init::Zeros(
        bn2_->parameter(BatchNorm2d::kParamWeightName));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto &x = input_tensors[0];
  auto out = (*conv1_)({x})[0];
  out = (*bn1_)({out})[0];
  out = (*relu_)({out})[0];
  out = (*conv2_)({out})[0];
  out = (*bn2_)({out})[0];
  // The shortcut runs in parallel with conv1/conv2 and is added before the
  // block's final activation.
  const auto identity = downsample_ ? (*downsample_)({x})[0] : x;
  out = out + identity;
  return (*relu_)({out});
}

// ------------------------------------------------------------------ ResNet18

ResNet18::ResNet18(int64_t num_classes)
    : infini_train::nn::CloneableModule<ResNet18>(kType) {
  const auto &cfg = GetSharedModelConfigs().resnet18;
  CHECK_EQ(cfg.stages.size(), 4);

  conv1_ = MakeConv(cfg.stem_in_channels, cfg.stem_out_channels,
                    cfg.stem_kernel_size, cfg.stem_stride, cfg.stem_padding, 1);
  bn1_ = std::make_shared<BatchNorm2d>(cfg.stem_out_channels);
  relu_ = std::make_shared<ReLU>();
  modules_["conv1"] = conv1_;
  modules_["bn1"] = bn1_;
  modules_["relu"] = relu_;

  const auto make_layer = [](int64_t in_channels,
                             const ResNetStageConfig &stage) {
    std::vector<std::shared_ptr<Module>> blocks;
    blocks.reserve(static_cast<size_t>(stage.blocks));
    int64_t current = in_channels;
    for (int64_t i = 0; i < stage.blocks; ++i) {
      const int64_t s = i == 0 ? stage.stride : 1;
      blocks.push_back(
          std::make_shared<BasicBlock>(current, stage.out_channels, s));
      current = stage.out_channels;
    }
    return std::make_shared<Sequential>(std::move(blocks));
  };

  int64_t in_channels = cfg.stem_out_channels;
  layer1_ = make_layer(in_channels, cfg.stages[0]);
  in_channels = cfg.stages[0].out_channels;
  layer2_ = make_layer(in_channels, cfg.stages[1]);
  in_channels = cfg.stages[1].out_channels;
  layer3_ = make_layer(in_channels, cfg.stages[2]);
  in_channels = cfg.stages[2].out_channels;
  layer4_ = make_layer(in_channels, cfg.stages[3]);
  in_channels = cfg.stages[3].out_channels;

  modules_["layer1"] = layer1_;
  modules_["layer2"] = layer2_;
  modules_["layer3"] = layer3_;
  modules_["layer4"] = layer4_;

  avgpool_ = std::make_shared<AdaptiveAvgPool2d>(1);
  flatten_ = std::make_shared<Flatten>(1);
  fc_ = std::make_shared<Linear>(in_channels, num_classes);
  modules_["avgpool"] = avgpool_;
  modules_["flatten"] = flatten_;
  modules_["fc"] = fc_;
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*conv1_)(input_tensors)[0];
  out = (*bn1_)({out})[0];
  out = (*relu_)({out})[0];
  out = (*layer1_)({out})[0];
  out = (*layer2_)({out})[0];
  out = (*layer3_)({out})[0];
  out = (*layer4_)({out})[0];
  out = (*avgpool_)({out})[0];
  out = (*flatten_)({out})[0];
  return (*fc_)({out});
}

// ----------------------------------------------------------- InvertedResidual

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio) {
  const int64_t hidden = in_channels * expand_ratio;
  std::vector<std::shared_ptr<Module>> layers;
  const auto &cfg = GetSharedModelConfigs().mobilenetv2;
  const auto conv_bn_relu6 = [&cfg](std::shared_ptr<Module> conv,
                                    int64_t channels) {
    // Reduce sensitivity to rounding near the ReLU6 boundaries at startup.
    auto bn = std::make_shared<BatchNorm2d>(channels);
    bn->parameter(BatchNorm2d::kParamWeightName)->Fill(cfg.relu6_bn_scale);
    bn->parameter(BatchNorm2d::kParamBiasName)->Fill(cfg.relu6_bn_bias);
    return std::make_shared<Sequential>(
        MakeSequentialLayers({std::move(conv), bn, std::make_shared<ReLU6>()}));
  };
  if (expand_ratio != 1) {
    layers.push_back(
        conv_bn_relu6(MakeConv(in_channels, hidden, 1, 1, 0, 1), hidden));
  }
  // Keep Conv-BN-ReLU6 blocks nested like torchvision so state-dict paths
  // match, including the expansion-ratio-one case.
  layers.push_back(
      conv_bn_relu6(MakeConv(hidden, hidden, 3, stride, 1, hidden), hidden));
  layers.push_back(MakeConv(hidden, out_channels, 1, 1, 0, 1));
  auto projection_bn = std::make_shared<BatchNorm2d>(out_channels);
  use_residual_ = stride == 1 && in_channels == out_channels;
  if (use_residual_) {
    // Start near identity while retaining gradients through the branch.
    projection_bn->parameter(BatchNorm2d::kParamWeightName)
        ->Fill(cfg.residual_bn_scale);
  }
  layers.push_back(projection_bn);

  conv_ = std::make_shared<Sequential>(std::move(layers));
  modules_["conv"] = conv_;
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*conv_)(input_tensors)[0];
  if (use_residual_) {
    out = out + input_tensors[0];
  }
  return {out};
}

// --------------------------------------------------------------- MobileNetV2

MobileNetV2::MobileNetV2(int64_t num_classes)
    : infini_train::nn::CloneableModule<MobileNetV2>(kType) {
  const auto &cfg = GetSharedModelConfigs().mobilenetv2;

  std::vector<std::shared_ptr<Module>> features;
  features.push_back(std::make_shared<Sequential>(MakeSequentialLayers(
      {MakeConv(cfg.stem_in_channels, cfg.stem_out_channels, 3, cfg.stem_stride,
                1, 1),
       std::make_shared<BatchNorm2d>(cfg.stem_out_channels),
       std::make_shared<ReLU6>()})));

  int64_t in_channels = cfg.stem_out_channels;
  for (const auto &block : cfg.inverted_residual_setting) {
    for (int64_t i = 0; i < block.repeats; ++i) {
      const int64_t stride = i == 0 ? block.stride : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          in_channels, block.out_channels, stride, block.expand_ratio));
      in_channels = block.out_channels;
    }
  }
  // The final ReLU6 precedes global pooling. A smaller shift keeps it
  // nonlinear even with just four spatial values per channel.
  auto head_bn = std::make_shared<BatchNorm2d>(cfg.last_channel);
  head_bn->parameter(BatchNorm2d::kParamWeightName)->Fill(cfg.relu6_bn_scale);
  head_bn->parameter(BatchNorm2d::kParamBiasName)->Fill(cfg.head_bn_bias);
  features.push_back(std::make_shared<Sequential>(
      MakeSequentialLayers({MakeConv(in_channels, cfg.last_channel, 1, 1, 0, 1),
                            head_bn, std::make_shared<ReLU6>()})));

  features_ = std::make_shared<Sequential>(std::move(features));
  avgpool_ = std::make_shared<AdaptiveAvgPool2d>(1);
  flatten_ = std::make_shared<Flatten>(1);
  // torchvision wraps the classifier in Sequential(Dropout, Linear); Dropout is
  // a no-op at inference and unnecessary while training CIFAR-10, so an
  // Identity keeps the same parameter keys.
  classifier_ = std::make_shared<Sequential>(MakeSequentialLayers(
      {std::make_shared<Identity>(),
       std::make_shared<Linear>(cfg.last_channel, num_classes)}));

  modules_["features"] = features_;
  modules_["avgpool"] = avgpool_;
  modules_["flatten"] = flatten_;
  modules_["classifier"] = classifier_;
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto out = (*features_)(input_tensors)[0];
  out = (*avgpool_)({out})[0];
  out = (*flatten_)({out})[0];
  return (*classifier_)({out});
}
