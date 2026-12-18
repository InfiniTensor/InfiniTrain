#include "example/cifar10/models.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {

namespace {

// Minimal recursive-descent JSON parser for example/cifar10/model_config.json.
struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;

  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data =
      nullptr;

  bool IsObject() const { return std::holds_alternative<Object>(data); }
  bool IsArray() const { return std::holds_alternative<Array>(data); }
  bool IsNumber() const { return std::holds_alternative<double>(data); }
  bool IsBool() const { return std::holds_alternative<bool>(data); }
  bool IsString() const { return std::holds_alternative<std::string>(data); }

  const Object &AsObject() const {
    CHECK(IsObject()) << "Expected JSON object";
    return std::get<Object>(data);
  }
  const Array &AsArray() const {
    CHECK(IsArray()) << "Expected JSON array";
    return std::get<Array>(data);
  }
  double AsDouble() const {
    CHECK(IsNumber()) << "Expected JSON number";
    return std::get<double>(data);
  }
  int64_t AsInt64() const {
    return static_cast<int64_t>(std::llround(AsDouble()));
  }
  float AsFloat() const { return static_cast<float>(AsDouble()); }
  bool AsBool() const {
    CHECK(IsBool()) << "Expected JSON boolean";
    return std::get<bool>(data);
  }
  const std::string &AsString() const {
    CHECK(IsString()) << "Expected JSON string";
    return std::get<std::string>(data);
  }

  const JsonValue &At(const std::string &key) const {
    const auto &obj = AsObject();
    const auto it = obj.find(key);
    CHECK(it != obj.end()) << "Missing JSON key: " << key;
    return it->second;
  }
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view text) : text_(text) {}

  JsonValue Parse() {
    SkipWhitespace();
    auto val = ParseValue();
    SkipWhitespace();
    CHECK_EQ(pos_, text_.size())
        << "Unexpected trailing JSON content at byte " << pos_;
    return val;
  }

 private:
  void SkipWhitespace() {
    while (pos_ < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
  }

  char Peek() const {
    CHECK_LT(pos_, text_.size()) << "Unexpected end of JSON input";
    return text_[pos_];
  }

  char Consume() {
    const char c = Peek();
    ++pos_;
    return c;
  }

  JsonValue ParseValue() {
    SkipWhitespace();
    const char c = Peek();
    if (c == '{') {
      return ParseObject();
    }
    if (c == '[') {
      return ParseArray();
    }
    if (c == '"') {
      JsonValue v;
      v.data = ParseString();
      return v;
    }
    if (c == 't' || c == 'f') {
      return ParseBool();
    }
    if (c == 'n') {
      CHECK(text_.substr(pos_, 4) == "null") << "Invalid JSON literal";
      pos_ += 4;
      return JsonValue{};
    }
    return ParseNumber();
  }

  JsonValue ParseObject() {
    CHECK_EQ(Consume(), '{');
    JsonValue::Object obj;
    SkipWhitespace();
    if (Peek() == '}') {
      ++pos_;
      JsonValue v;
      v.data = std::move(obj);
      return v;
    }
    while (true) {
      SkipWhitespace();
      std::string key = ParseString();
      SkipWhitespace();
      CHECK_EQ(Consume(), ':') << "Expected ':' after JSON key " << key;
      obj.emplace(std::move(key), ParseValue());
      SkipWhitespace();
      const char sep = Consume();
      if (sep == '}') {
        break;
      }
      CHECK_EQ(sep, ',') << "Expected ',' or '}' in JSON object";
    }
    JsonValue v;
    v.data = std::move(obj);
    return v;
  }

  JsonValue ParseArray() {
    CHECK_EQ(Consume(), '[');
    JsonValue::Array arr;
    SkipWhitespace();
    if (Peek() == ']') {
      ++pos_;
      JsonValue v;
      v.data = std::move(arr);
      return v;
    }
    while (true) {
      arr.push_back(ParseValue());
      SkipWhitespace();
      const char sep = Consume();
      if (sep == ']') {
        break;
      }
      CHECK_EQ(sep, ',') << "Expected ',' or ']' in JSON array";
    }
    JsonValue v;
    v.data = std::move(arr);
    return v;
  }

  std::string ParseString() {
    CHECK_EQ(Consume(), '"');
    std::string out;
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') {
        return out;
      }
      if (c == '\\') {
        CHECK_LT(pos_, text_.size()) << "Incomplete escape sequence in JSON";
        const char esc = text_[pos_++];
        switch (esc) {
          case '"':
            out.push_back('"');
            break;
          case '\\':
            out.push_back('\\');
            break;
          case '/':
            out.push_back('/');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          default:
            LOG(FATAL) << "Unsupported escape in JSON string: \\" << esc;
        }
      } else {
        out.push_back(c);
      }
    }
    LOG(FATAL) << "Unterminated JSON string";
    return out;
  }

  JsonValue ParseBool() {
    JsonValue v;
    if (text_.substr(pos_, 4) == "true") {
      pos_ += 4;
      v.data = true;
      return v;
    }
    if (text_.substr(pos_, 5) == "false") {
      pos_ += 5;
      v.data = false;
      return v;
    }
    LOG(FATAL) << "Invalid JSON boolean at byte " << pos_;
    return v;
  }

  JsonValue ParseNumber() {
    const size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') {
      ++pos_;
    }
    while (pos_ < text_.size() &&
           (std::isdigit(static_cast<unsigned char>(text_[pos_])) ||
            text_[pos_] == '.' || text_[pos_] == 'e' || text_[pos_] == 'E' ||
            text_[pos_] == '+' || text_[pos_] == '-')) {
      ++pos_;
    }
    const std::string token(text_.substr(start, pos_ - start));
    char *end_ptr = nullptr;
    const double val = std::strtod(token.c_str(), &end_ptr);
    CHECK(end_ptr != token.c_str() && *end_ptr == '\0')
        << "Invalid JSON number: " << token;
    JsonValue v;
    v.data = val;
    return v;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

ConvSpec ParseConvSpec(const JsonValue &obj) {
  ConvSpec spec;
  spec.out_channels = obj.At("out_channels").AsInt64();
  spec.kernel_size = obj.At("kernel_size").AsInt64();
  spec.stride = obj.At("stride").AsInt64();
  spec.padding = obj.At("padding").AsInt64();
  spec.bias = obj.At("bias").AsBool();
  return spec;
}

// Creates a Conv2d and explicitly re-initializes weights serially with
// KaimingNormal(mode=kFanOut, nonlinearity=kReLU) using the model PRNG.
std::shared_ptr<nn::Conv2d> MakeKaimingConv2d(
    int64_t in_channels, int64_t out_channels, int64_t kernel_size,
    int64_t stride, int64_t padding, int64_t groups, bool bias,
    std::mt19937 *gen, Device device) {
  auto conv = std::make_shared<nn::Conv2d>(
      in_channels, out_channels, kernel_size, stride, padding,
      /*dilation=*/1, groups, bias, device);
  nn::init::KaimingNormal(conv->parameter(nn::Conv2d::kParamWeightName), 0.0f,
                          nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, gen);
  if (bias) {
    nn::init::Zeros(conv->parameter(nn::Conv2d::kParamBiasName));
  }
  return conv;
}

std::shared_ptr<nn::BatchNorm2d> MakeBatchNorm2d(int64_t num_features,
                                                 float eps, float momentum,
                                                 Device device) {
  return std::make_shared<nn::BatchNorm2d>(num_features, eps, momentum,
                                           /*affine=*/true,
                                           /*track_running_stats=*/true,
                                           device);
}

std::shared_ptr<nn::Sequential> MakeConvBNReLU6(
    int64_t in_channels, int64_t out_channels, int64_t kernel_size,
    int64_t stride, int64_t groups, float bn_eps, float bn_momentum,
    std::mt19937 *gen, Device device) {
  const int64_t padding = (kernel_size - 1) / 2;
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.reserve(3);
  layers.push_back(MakeKaimingConv2d(in_channels, out_channels, kernel_size,
                                     stride, padding, groups, /*bias=*/false,
                                     gen, device));
  layers.push_back(MakeBatchNorm2d(out_channels, bn_eps, bn_momentum, device));
  layers.push_back(std::make_shared<nn::ReLU6>());
  return std::make_shared<nn::Sequential>(std::move(layers));
}

}  // namespace

std::filesystem::path DefaultModelConfigPath() {
  const std::filesystem::path cwd_candidate(
      "example/cifar10/model_config.json");
  if (std::filesystem::exists(cwd_candidate)) {
    return cwd_candidate;
  }
  const std::filesystem::path source_candidate =
      std::filesystem::path(__FILE__).parent_path() / "model_config.json";
  if (std::filesystem::exists(source_candidate)) {
    return source_candidate;
  }
  return cwd_candidate;
}

Cifar10ModelConfigs LoadModelConfigs(const std::filesystem::path &config_path) {
  const std::filesystem::path resolved =
      config_path.empty() ? DefaultModelConfigPath() : config_path;
  std::ifstream ifs(resolved);
  CHECK(ifs.is_open()) << "Failed to open CIFAR-10 model config: " << resolved;
  const std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());

  JsonParser parser(content);
  const JsonValue root = parser.Parse();

  Cifar10ModelConfigs configs;

  // Dataset normalization config.
  const auto &ds = root.At("dataset");
  configs.dataset.num_classes = ds.At("num_classes").AsInt64();
  configs.dataset.in_channels = ds.At("in_channels").AsInt64();
  configs.dataset.image_size = ds.At("image_size").AsInt64();
  CHECK_EQ(configs.dataset.num_classes, 10)
      << "CIFAR-10 dataset expects num_classes == 10";
  CHECK_EQ(configs.dataset.in_channels, 3)
      << "CIFAR-10 dataset expects in_channels == 3";
  CHECK_EQ(configs.dataset.image_size, 32)
      << "CIFAR-10 dataset expects image_size == 32";
  const auto &mean_arr = ds.At("mean").AsArray();
  const auto &std_arr = ds.At("std").AsArray();
  CHECK_EQ(mean_arr.size(), 3u);
  CHECK_EQ(std_arr.size(), 3u);
  for (size_t c = 0; c < 3; ++c) {
    configs.dataset.mean[c] = mean_arr[c].AsFloat();
    configs.dataset.std[c] = std_arr[c].AsFloat();
  }

  // ResNet-18 config.
  const auto &rn = root.At("resnet18");
  configs.resnet18.in_channels = rn.At("in_channels").AsInt64();
  configs.resnet18.num_classes = rn.At("num_classes").AsInt64();
  configs.resnet18.stem = ParseConvSpec(rn.At("stem"));
  configs.resnet18.bn_eps = rn.At("bn_eps").AsFloat();
  configs.resnet18.bn_momentum = rn.At("bn_momentum").AsFloat();
  for (const auto &stage_val : rn.At("stages").AsArray()) {
    ResNetStageSpec stage;
    stage.name = stage_val.At("name").AsString();
    stage.out_channels = stage_val.At("out_channels").AsInt64();
    stage.blocks = stage_val.At("blocks").AsInt64();
    stage.stride = stage_val.At("stride").AsInt64();
    configs.resnet18.stages.push_back(std::move(stage));
  }

  // MobileNetV2 config.
  const auto &mn = root.At("mobilenet_v2");
  configs.mobilenet_v2.in_channels = mn.At("in_channels").AsInt64();
  configs.mobilenet_v2.num_classes = mn.At("num_classes").AsInt64();
  configs.mobilenet_v2.width_mult = mn.At("width_mult").AsFloat();
  configs.mobilenet_v2.round_nearest = mn.At("round_nearest").AsInt64();
  configs.mobilenet_v2.stem = ParseConvSpec(mn.At("stem"));
  configs.mobilenet_v2.last_channel = mn.At("last_channel").AsInt64();
  configs.mobilenet_v2.bn_eps = mn.At("bn_eps").AsFloat();
  configs.mobilenet_v2.bn_momentum = mn.At("bn_momentum").AsFloat();
  configs.mobilenet_v2.dropout = mn.At("dropout").AsFloat();
  for (const auto &row_val : mn.At("inverted_residual_setting").AsArray()) {
    const auto &row = row_val.AsArray();
    CHECK_EQ(row.size(), 4u);
    InvertedResidualSpec spec;
    spec.expand_ratio = row[0].AsInt64();
    spec.out_channels = row[1].AsInt64();
    spec.num_blocks = row[2].AsInt64();
    spec.stride = row[3].AsInt64();
    configs.mobilenet_v2.inverted_residual_setting.push_back(spec);
  }

  return configs;
}

int64_t MakeDivisible(float value, int64_t divisor, int64_t min_value) {
  CHECK_GT(divisor, 0);
  if (min_value < 0) {
    min_value = divisor;
  }
  int64_t new_v = std::max<int64_t>(
      min_value,
      (static_cast<int64_t>(value + static_cast<float>(divisor) / 2.0f) /
       divisor) *
          divisor);
  if (static_cast<float>(new_v) < 0.9f * value) {
    new_v += divisor;
  }
  return new_v;
}

// -----------------------------------------------------------------------------
// ResNet-18
// -----------------------------------------------------------------------------

BasicBlock::BasicBlock(int64_t in_planes, int64_t out_planes, int64_t stride,
                       float bn_eps, float bn_momentum, std::mt19937 *gen,
                       Device device)
    : CloneableModule(kType) {
  device_ = device;
  modules_["conv1"] =
      MakeKaimingConv2d(in_planes, out_planes, /*kernel_size=*/3, stride,
                        /*padding=*/1, /*groups=*/1,
                        /*bias=*/false, gen, device);
  modules_["bn1"] = MakeBatchNorm2d(out_planes, bn_eps, bn_momentum, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = MakeKaimingConv2d(out_planes, out_planes,
                                        /*kernel_size=*/3, /*stride=*/1,
                                        /*padding=*/1, /*groups=*/1,
                                        /*bias=*/false, gen, device);
  modules_["bn2"] = MakeBatchNorm2d(out_planes, bn_eps, bn_momentum, device);

  if (stride != 1 || in_planes != out_planes) {
    has_downsample_ = true;
    std::vector<std::shared_ptr<nn::Module>> ds_layers;
    ds_layers.reserve(2);
    ds_layers.push_back(MakeKaimingConv2d(in_planes, out_planes,
                                          /*kernel_size=*/1, stride,
                                          /*padding=*/0, /*groups=*/1,
                                          /*bias=*/false, gen, device));
    ds_layers.push_back(
        MakeBatchNorm2d(out_planes, bn_eps, bn_momentum, device));
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(ds_layers));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  const auto identity_input = input_tensors[0];

  auto out = (*modules_.at("conv1"))({identity_input});
  out = (*modules_.at("bn1"))(out);
  out = (*modules_.at("relu"))(out);
  out = (*modules_.at("conv2"))(out);
  out = (*modules_.at("bn2"))(out);

  auto shortcut = identity_input;
  if (has_downsample_) {
    // Pass a fresh temporary vector because Sequential::Forward mutates its
    // input vector reference in place.
    shortcut = (*modules_.at("downsample"))({identity_input})[0];
  }
  out[0] = out[0] + shortcut;
  out = (*modules_.at("relu"))(out);
  return out;
}

ResNet18::ResNet18(const ResNet18Config &config, uint32_t seed, Device device)
    : CloneableModule(kType) {
  CHECK(!config.stages.empty()) << "ResNet18 requires at least one stage";
  device_ = device;
  std::mt19937 gen(seed);

  modules_["conv1"] = MakeKaimingConv2d(
      config.in_channels, config.stem.out_channels, config.stem.kernel_size,
      config.stem.stride, config.stem.padding, /*groups=*/1, config.stem.bias,
      &gen, device);
  modules_["bn1"] = MakeBatchNorm2d(config.stem.out_channels, config.bn_eps,
                                    config.bn_momentum, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  int64_t in_planes = config.stem.out_channels;
  stage_names_.reserve(config.stages.size());
  for (const auto &stage : config.stages) {
    CHECK_GT(stage.blocks, 0);
    std::vector<std::shared_ptr<nn::Module>> blocks;
    blocks.reserve(static_cast<size_t>(stage.blocks));
    for (int64_t b = 0; b < stage.blocks; ++b) {
      const int64_t stride = (b == 0) ? stage.stride : 1;
      blocks.push_back(std::make_shared<BasicBlock>(
          in_planes, stage.out_channels, stride, config.bn_eps,
          config.bn_momentum, &gen, device));
      in_planes = stage.out_channels;
    }
    modules_[stage.name] = std::make_shared<nn::Sequential>(std::move(blocks));
    stage_names_.push_back(stage.name);
  }

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);

  auto fc = std::make_shared<nn::Linear>(in_planes, config.num_classes,
                                         /*bias=*/true, device);
  // PyTorch default Linear init: KaimingUniform(a=sqrt(5)) == Uniform(-b, b)
  // with b = 1 / sqrt(fan_in), applied serially with &gen.
  const float bound = 1.0f / std::sqrt(static_cast<float>(in_planes));
  nn::init::Uniform(fc->parameter(nn::Linear::kParamWeightName), -bound, bound,
                    &gen);
  nn::init::Uniform(fc->parameter(nn::Linear::kParamBiasName), -bound, bound,
                    &gen);
  modules_["fc"] = std::move(fc);
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  auto x = (*modules_.at("conv1"))(input_tensors);
  x = (*modules_.at("bn1"))(x);
  x = (*modules_.at("relu"))(x);
  for (const auto &stage_name : stage_names_) {
    x = (*modules_.at(stage_name))(x);
  }
  x = (*modules_.at("avgpool"))(x);
  x = (*modules_.at("flatten"))(x);
  x = (*modules_.at("fc"))(x);
  return x;
}

// -----------------------------------------------------------------------------
// MobileNetV2
// -----------------------------------------------------------------------------

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio,
                                   float bn_eps, float bn_momentum,
                                   std::mt19937 *gen, Device device)
    : CloneableModule(kType),
      use_res_connect_(stride == 1 && in_channels == out_channels) {
  CHECK(stride == 1 || stride == 2)
      << "InvertedResidual stride must be 1 or 2, got " << stride;
  device_ = device;

  const int64_t hidden_dim = in_channels * expand_ratio;
  std::vector<std::shared_ptr<nn::Module>> layers;
  if (expand_ratio != 1) {
    // 1x1 pointwise expansion.
    layers.push_back(MakeConvBNReLU6(in_channels, hidden_dim, /*kernel_size=*/1,
                                     /*stride=*/1, /*groups=*/1, bn_eps,
                                     bn_momentum, gen, device));
  }
  // 3x3 depthwise convolution.
  layers.push_back(MakeConvBNReLU6(hidden_dim, hidden_dim, /*kernel_size=*/3,
                                   stride, /*groups=*/hidden_dim, bn_eps,
                                   bn_momentum, gen, device));
  // 1x1 linear pointwise projection (no activation).
  layers.push_back(MakeKaimingConv2d(hidden_dim, out_channels,
                                     /*kernel_size=*/1, /*stride=*/1,
                                     /*padding=*/0, /*groups=*/1,
                                     /*bias=*/false, gen, device));
  layers.push_back(MakeBatchNorm2d(out_channels, bn_eps, bn_momentum, device));

  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  const auto identity = input_tensors[0];
  // Pass a fresh temporary vector so Sequential::Forward does not overwrite
  // the caller's input_tensors reference.
  auto out = (*modules_.at("conv"))({identity});
  if (use_res_connect_) {
    return {identity + out[0]};
  }
  return out;
}

MobileNetV2::MobileNetV2(const MobileNetV2Config &config, uint32_t seed,
                         Device device)
    : CloneableModule(kType) {
  CHECK_GT(config.width_mult, 0.0f) << "MobileNetV2 width_mult must be > 0";
  CHECK_EQ(config.dropout, 0.0f)
      << "MobileNetV2 classifier omits Dropout (expected dropout == 0.0)";
  CHECK_EQ(config.stem.padding, (config.stem.kernel_size - 1) / 2)
      << "MobileNetV2 stem expects same-padding (kernel_size - 1) / 2";
  CHECK(!config.stem.bias) << "MobileNetV2 stem conv expects bias == false";
  device_ = device;
  std::mt19937 gen(seed);

  int64_t input_channel = MakeDivisible(
      static_cast<float>(config.stem.out_channels) * config.width_mult,
      config.round_nearest);
  const int64_t last_channel =
      MakeDivisible(static_cast<float>(config.last_channel) *
                        std::max(1.0f, config.width_mult),
                    config.round_nearest);

  std::vector<std::shared_ptr<nn::Module>> features;
  // Stem: Conv2d(3, input_channel, k=3, s=1, p=1) -> BN -> ReLU6.
  features.push_back(
      MakeConvBNReLU6(config.in_channels, input_channel,
                      config.stem.kernel_size, config.stem.stride, /*groups=*/1,
                      config.bn_eps, config.bn_momentum, &gen, device));

  // Inverted residual blocks.
  for (const auto &spec : config.inverted_residual_setting) {
    const int64_t output_channel =
        MakeDivisible(static_cast<float>(spec.out_channels) * config.width_mult,
                      config.round_nearest);
    for (int64_t i = 0; i < spec.num_blocks; ++i) {
      const int64_t stride = (i == 0) ? spec.stride : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          input_channel, output_channel, stride, spec.expand_ratio,
          config.bn_eps, config.bn_momentum, &gen, device));
      input_channel = output_channel;
    }
  }

  // Tail: Conv2d(input_channel, last_channel, k=1) -> BN -> ReLU6.
  features.push_back(MakeConvBNReLU6(input_channel, last_channel,
                                     /*kernel_size=*/1, /*stride=*/1,
                                     /*groups=*/1, config.bn_eps,
                                     config.bn_momentum, &gen, device));

  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);

  // Classifier head omits Dropout(0.2) (not implemented in InfiniTrain; also
  // keeps forward/backward alignment strictly deterministic). Initialization
  // follows torchvision MobileNetV2: Normal(0, 0.01) weight and zero bias.
  auto classifier = std::make_shared<nn::Linear>(
      last_channel, config.num_classes, /*bias=*/true, device);
  nn::init::Normal(classifier->parameter(nn::Linear::kParamWeightName), 0.0f,
                   0.01f, &gen);
  nn::init::Zeros(classifier->parameter(nn::Linear::kParamBiasName));
  modules_["classifier"] = std::move(classifier);
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  // Copy input_tensors so Sequential::Forward does not mutate caller storage.
  std::vector<std::shared_ptr<Tensor>> x = input_tensors;
  x = (*modules_.at("features"))(x);
  x = (*modules_.at("avgpool"))(x);
  x = (*modules_.at("flatten"))(x);
  x = (*modules_.at("classifier"))(x);
  return x;
}

std::shared_ptr<nn::Module> CreateCifar10Model(
    const std::string &model_name, const Cifar10ModelConfigs &configs,
    uint32_t seed, float width_mult_override, Device device) {
  if (model_name == "resnet18") {
    return std::make_shared<ResNet18>(configs.resnet18, seed, device);
  }
  if (model_name == "mobilenet_v2") {
    MobileNetV2Config cfg = configs.mobilenet_v2;
    if (width_mult_override > 0.0f) {
      cfg.width_mult = width_mult_override;
    }
    return std::make_shared<MobileNetV2>(cfg, seed, device);
  }
  LOG(FATAL) << "Unsupported CIFAR-10 model: " << model_name
             << " (expected 'resnet18' or 'mobilenet_v2')";
  return nullptr;
}

}  // namespace infini_train::example::cifar10
