#include "example/cifar10/mobilenet_v2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/dropout.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {
int64_t MakeDivisible(float v, int64_t divisor = 8) {
  int64_t new_v = std::max<int64_t>(
      divisor, static_cast<int64_t>(v + static_cast<float>(divisor) / 2.0f) /
                   divisor * divisor);
  if (static_cast<float>(new_v) < 0.9f * v) {
    new_v += divisor;
  }
  return new_v;
}

bool UseVisionFusion() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DISABLE_FUSION");
    return !(env != nullptr &&
             (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0));
  }();
  return enabled;
}

bool UseBnAddFusion() {
  static const bool enabled = []() {
    if (!UseVisionFusion()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_DISABLE_BN_ADD_FUSION");
    return !(env != nullptr &&
             (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0));
  }();
  return enabled;
}

bool UseFusedDwBn() {
  static const bool enabled = []() {
    if (!UseVisionFusion()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_FUSED_DW_BN");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool UseFusedBnDwBn() {
  static const bool enabled = []() {
    if (!UseFusedDwBn()) {
      return false;
    }
    const char *env = std::getenv("INFINITRAIN_FUSED_BN_DW_BN");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

class FusedConvBNReLU6 : public nn::CloneableModule<FusedConvBNReLU6> {
 public:
  static constexpr char kType[] = "Sequential";

  FusedConvBNReLU6(int64_t in_planes, int64_t out_planes, int64_t kernel_size,
                   int64_t stride, int64_t groups, Device device)
      : CloneableModule(kType),
        is_dw_3x3_(kernel_size == 3 && (stride == 1 || stride == 2) &&
                   groups == in_planes && in_planes == out_planes),
        stride_(stride) {
    const int64_t padding = (kernel_size - 1) / 2;
    modules_["0"] =
        std::make_shared<nn::Conv2d>(in_planes, out_planes, kernel_size, stride,
                                     padding, 1, groups, false, device);
    modules_["1"] = std::make_shared<nn::BatchNorm2d>(out_planes, 1e-5f, 0.1f,
                                                      true, true, device);
    modules_["2"] = std::make_shared<nn::ReLU6>();
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    if (is_dw_3x3_ && UseFusedDwBn() && !input_tensors.empty()) {
      const auto &x = input_tensors[0];
      const auto &dims = x->Dims();
      if (x->GetDevice().IsCUDA() && dims.size() == 4 && dims[2] == dims[3] &&
          (x->Dtype() == DataType::kFLOAT32 ||
           x->Dtype() == DataType::kBFLOAT16)) {
        const int64_t side = dims[2];
        const bool fast_shape =
            (stride_ == 1 &&
             (side == 4 || side == 8 || side == 16 || side == 32)) ||
            (stride_ == 2 && (side == 8 || side == 16 || side == 32));
        if (fast_shape) {
          return static_cast<nn::BatchNorm2d *>(modules_["1"].get())
              ->ForwardWithDepthwiseConv3x3Activation(
                  {x, modules_["0"]->parameter(nn::Conv2d::kParamWeightName)},
                  stride_, 2);
        }
      }
    }
    auto h = (*modules_["0"])(input_tensors)[0];
    if (UseVisionFusion()) {
      return static_cast<nn::BatchNorm2d *>(modules_["1"].get())
          ->ForwardWithActivation({h}, 2);
    }
    h = (*modules_["1"])({h})[0];
    return (*modules_["2"])({h});
  }

  nn::Module *conv_module() const { return modules_.at("0").get(); }
  nn::BatchNorm2d *bn_module() const {
    return static_cast<nn::BatchNorm2d *>(modules_.at("1").get());
  }
  bool is_dw_3x3() const { return is_dw_3x3_; }
  int64_t stride() const { return stride_; }

 private:
  bool is_dw_3x3_ = false;
  int64_t stride_ = 1;
};

class FusedInvertedResidualConv
    : public nn::CloneableModule<FusedInvertedResidualConv> {
 public:
  static constexpr char kType[] = "Sequential";

  explicit FusedInvertedResidualConv(
      std::vector<std::shared_ptr<nn::Module>> &&layers)
      : CloneableModule(kType), num_layers_(static_cast<int>(layers.size())) {
    for (int i = 0; i < num_layers_; ++i) {
      modules_[std::to_string(i)] = std::move(layers[i]);
    }
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    CHECK_EQ(input_tensors.size(), 1);
    auto h = ForwardPrefix(input_tensors[0]);
    return (*modules_[std::to_string(num_layers_ - 1)])({h});
  }

  std::vector<std::shared_ptr<Tensor>> ForwardWithResidual(
      const std::shared_ptr<Tensor> &x) {
    auto h = ForwardPrefix(x);
    return static_cast<nn::BatchNorm2d *>(
               modules_[std::to_string(num_layers_ - 1)].get())
        ->ForwardWithAddActivation({h, x}, 0);
  }

 private:
  std::shared_ptr<Tensor> ForwardPrefix(const std::shared_ptr<Tensor> &x) {
    if (num_layers_ == 4 && UseFusedBnDwBn()) {
      auto *expand_mod =
          static_cast<FusedConvBNReLU6 *>(modules_.at("0").get());
      auto *dw_mod = static_cast<FusedConvBNReLU6 *>(modules_.at("1").get());
      const auto &dims = x->Dims();
      if (dw_mod->is_dw_3x3() && x->GetDevice().IsCUDA() && dims.size() == 4 &&
          dims[2] == dims[3] &&
          (x->Dtype() == DataType::kFLOAT32 ||
           x->Dtype() == DataType::kBFLOAT16)) {
        const int64_t side = dims[2];
        const int64_t stride = dw_mod->stride();
        const bool fast_shape =
            (stride == 1 &&
             (side == 4 || side == 8 || side == 16 || side == 32)) ||
            (stride == 2 && (side == 8 || side == 16 || side == 32));
        if (fast_shape) {
          auto h = (*expand_mod->conv_module())({x})[0];
          h = dw_mod->bn_module()
                  ->ForwardWithPreBatchNormDepthwiseConv3x3Activation(
                      {h, dw_mod->conv_module()->parameter(
                              nn::Conv2d::kParamWeightName)},
                      expand_mod->bn_module(), stride, 2, 2)[0];
          return (*modules_.at("2"))({h})[0];
        }
      }
    }
    std::vector<std::shared_ptr<Tensor>> h = {x};
    for (int i = 0; i + 1 < num_layers_; ++i) {
      h = (*modules_[std::to_string(i)])(h);
    }
    return h[0];
  }

  int num_layers_ = 0;
};

std::shared_ptr<nn::Module> MakeConvBNReLU6(int64_t in_planes,
                                            int64_t out_planes,
                                            int64_t kernel_size, int64_t stride,
                                            int64_t groups, Device device) {
  return std::make_shared<FusedConvBNReLU6>(in_planes, out_planes, kernel_size,
                                            stride, groups, device);
}
}  // namespace

InvertedResidual::InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                                   int64_t expand_ratio, Device device)
    : CloneableModule(kType),
      stride_(stride),
      use_res_connect_(stride == 1 && inp == oup) {
  CHECK(stride == 1 || stride == 2);
  const int64_t hidden_dim = inp * expand_ratio;
  std::vector<std::shared_ptr<nn::Module>> layers;
  if (expand_ratio != 1) {
    layers.push_back(MakeConvBNReLU6(inp, hidden_dim, 1, 1, 1, device));
  }
  layers.push_back(
      MakeConvBNReLU6(hidden_dim, hidden_dim, 3, stride, hidden_dim, device));
  layers.push_back(std::make_shared<nn::Conv2d>(hidden_dim, oup, 1, 1, 0, 1, 1,
                                                false, device));
  layers.push_back(
      std::make_shared<nn::BatchNorm2d>(oup, 1e-5f, 0.1f, true, true, device));
  modules_["conv"] =
      std::make_shared<FusedInvertedResidualConv>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &x = input_tensors[0];
  if (use_res_connect_ && UseBnAddFusion()) {
    return static_cast<FusedInvertedResidualConv *>(modules_["conv"].get())
        ->ForwardWithResidual(x);
  }
  auto out = (*modules_["conv"])({x})[0];
  if (use_res_connect_) {
    out = std::make_shared<autograd::Add>()->Apply({x, out})[0];
  }
  return {out};
}

MobileNetV2::MobileNetV2(int64_t num_classes, float width_mult, float dropout,
                         bool cifar_stem, Device device, uint64_t seed)
    : CloneableModule(kType) {
  int64_t input_channel = MakeDivisible(32.0f * width_mult, 8);
  const int64_t last_channel =
      MakeDivisible(1280.0f * std::max(1.0f, width_mult), 8);

  const std::array<std::array<int64_t, 4>, 7> setting = {{
      {1, 16, 1, 1},
      {6, 24, 2, cifar_stem ? 1 : 2},
      {6, 32, 3, 2},
      {6, 64, 4, 2},
      {6, 96, 3, 1},
      {6, 160, 3, 2},
      {6, 320, 1, 1},
  }};

  std::vector<std::shared_ptr<nn::Module>> features;
  features.push_back(
      MakeConvBNReLU6(3, input_channel, 3, cifar_stem ? 1 : 2, 1, device));

  for (const auto &cfg : setting) {
    const int64_t t = cfg[0];
    const int64_t c = cfg[1];
    const int64_t n = cfg[2];
    const int64_t s = cfg[3];
    const int64_t output_channel =
        MakeDivisible(static_cast<float>(c) * width_mult, 8);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t stride = (i == 0) ? s : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          input_channel, output_channel, stride, t, device));
      input_channel = output_channel;
    }
  }

  features.push_back(
      MakeConvBNReLU6(input_channel, last_channel, 1, 1, 1, device));

  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);

  std::vector<std::shared_ptr<nn::Module>> classifier;
  classifier.push_back(std::make_shared<nn::Dropout>(dropout));
  classifier.push_back(
      std::make_shared<nn::Linear>(last_channel, num_classes, true, device));
  modules_["classifier"] =
      std::make_shared<nn::Sequential>(std::move(classifier));

  InitializeWeights(seed);
}

void MobileNetV2::InitializeWeights(uint64_t seed) {
  const auto sd = StateDict();
  std::vector<std::string> keys;
  keys.reserve(sd.size());
  for (const auto &[name, _] : sd) {
    keys.push_back(name);
  }
  std::sort(keys.begin(), keys.end());

  uint32_t offset = 0;
  for (const auto &name : keys) {
    const auto &param = sd.at(name);
    if (param->Dims().size() == 4) {
      std::mt19937 gen(static_cast<uint32_t>(seed) + offset++);
      nn::init::KaimingNormal(param, 0.0f, nn::init::KaimingMode::kFanOut,
                              nn::init::NonLinearityType::kReLU, gen);
    } else if (name == "classifier.1.weight") {
      std::mt19937 gen(static_cast<uint32_t>(seed) + offset++);
      nn::init::Normal(param, 0.0f, 0.01f, gen);
    } else if (name == "classifier.1.bias") {
      param->Fill(0.0f);
    }
  }
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto x = (*modules_["features"])({input_tensors[0]})[0];
  x = (*modules_["avgpool"])({x})[0];
  x = x->Flatten(1);
  x = (*modules_["classifier"])({x})[0];
  return {x};
}
}  // namespace infini_train::vision
