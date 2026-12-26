#include "example/cifar10/net.h"

#include <stddef.h>

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/global_module_hook_registry.h"
#include "infini_train/include/utils/precision_check_config.h"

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

class CastDtypeFunction : public autograd::Function {
 public:
  static constexpr char kType[] = "CastDtypeFunction";

  explicit CastDtypeFunction(DataType target_dtype)
      : Function(kType), target_dtype_(target_dtype) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    CHECK_EQ(input_tensors.size(), 1U);
    input_dtype_ = input_tensors[0]->Dtype();
    if (input_dtype_ == target_dtype_) {
      return input_tensors;
    }
    return {std::make_shared<Tensor>(input_tensors[0]->To(target_dtype_))};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    CHECK_EQ(grad_outputs.size(), 1U);
    if (grad_outputs[0]->Dtype() == input_dtype_) {
      return grad_outputs;
    }
    return {std::make_shared<Tensor>(grad_outputs[0]->To(input_dtype_))};
  }

 private:
  DataType target_dtype_ = DataType::kFLOAT32;
  DataType input_dtype_ = DataType::kFLOAT32;
};

std::vector<std::shared_ptr<Tensor>> CastToFloat32IfNeeded(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  if (x[0]->Dtype() == DataType::kFLOAT32) {
    return x;
  }
  return std::make_shared<CastDtypeFunction>(DataType::kFLOAT32)->Apply(x);
}
}  // namespace

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride, float bn_eps, float bn_momentum)
    : CloneableModule(kType) {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      in_channels, out_channels, /*kernel_size=*/3, /*stride=*/stride,
      /*padding=*/1, /*dilation=*/1, /*groups=*/1, /*bias=*/false);
  modules_["bn1"] =
      std::make_shared<nn::BatchNorm2d>(out_channels, bn_eps, bn_momentum);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(
      out_channels, out_channels, /*kernel_size=*/3, /*stride=*/1,
      /*padding=*/1, /*dilation=*/1, /*groups=*/1, /*bias=*/false);
  modules_["bn2"] =
      std::make_shared<nn::BatchNorm2d>(out_channels, bn_eps, bn_momentum);

  if (stride != 1 || in_channels != out_channels) {
    has_downsample_ = true;
    std::vector<std::shared_ptr<nn::Module>> ds_layers;
    ds_layers.push_back(std::make_shared<nn::Conv2d>(
        in_channels, out_channels, /*kernel_size=*/1, /*stride=*/stride,
        /*padding=*/0, /*dilation=*/1, /*groups=*/1, /*bias=*/false));
    ds_layers.push_back(
        std::make_shared<nn::BatchNorm2d>(out_channels, bn_eps, bn_momentum));
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(ds_layers));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto x = input_tensors[0];
  auto identity = x;

  const bool allow_fusion =
      !utils::GlobalModuleHookRegistry::Instance().HasModuleBackwardHooks() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;

  auto out = (*modules_["conv1"])({x});
  auto &bn1_mod = modules_["bn1"];
  auto &relu_mod = modules_["relu"];
  if (allow_fusion && !bn1_mod->HasLocalHooks() && !relu_mod->HasLocalHooks()) {
    if (auto *bn1 = dynamic_cast<nn::BatchNorm2d *>(bn1_mod.get())) {
      out = bn1->ForwardWithAct(out, autograd::BatchNormAct::kReLU);
    } else {
      out = (*bn1_mod)(out);
      out = (*relu_mod)(out);
    }
  } else {
    out = (*bn1_mod)(out);
    out = (*relu_mod)(out);
  }
  out = (*modules_["conv2"])(out);
  out = (*modules_["bn2"])(out);

  if (has_downsample_) {
    identity = (*modules_["downsample"])({x})[0];
  }

  if (allow_fusion && !relu_mod->HasLocalHooks() &&
      out[0]->Dims() == identity->Dims() &&
      out[0]->Dtype() == identity->Dtype()) {
    return std::make_shared<autograd::AddReLU>()->Apply({out[0], identity});
  }
  auto sum = out[0] + identity;
  return (*relu_mod)({sum});
}

CifarResNet18::CifarResNet18(int64_t num_classes, float bn_eps,
                             float bn_momentum, uint32_t init_seed)
    : CloneableModule(kType) {
  int64_t in_channels = 64;
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      /*in_channels=*/3, /*out_channels=*/64, /*kernel_size=*/3, /*stride=*/1,
      /*padding=*/1, /*dilation=*/1, /*groups=*/1, /*bias=*/false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(64, bn_eps, bn_momentum);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  modules_["layer1"] = MakeLayer(in_channels, 64, 2, 1, bn_eps, bn_momentum);
  modules_["layer2"] = MakeLayer(in_channels, 128, 2, 2, bn_eps, bn_momentum);
  modules_["layer3"] = MakeLayer(in_channels, 256, 2, 2, bn_eps, bn_momentum);
  modules_["layer4"] = MakeLayer(in_channels, 512, 2, 2, bn_eps, bn_momentum);
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["fc"] =
      std::make_shared<nn::Linear>(512, num_classes, /*bias=*/true);

  InitWeights(init_seed);
}

std::shared_ptr<nn::Module> CifarResNet18::MakeLayer(
    int64_t &in_channels, int64_t out_channels, int64_t num_blocks,
    int64_t stride, float bn_eps, float bn_momentum) {
  std::vector<std::shared_ptr<nn::Module>> blocks;
  blocks.reserve(static_cast<size_t>(num_blocks));
  blocks.push_back(std::make_shared<BasicBlock>(in_channels, out_channels,
                                                stride, bn_eps, bn_momentum));
  in_channels = out_channels;
  for (int64_t i = 1; i < num_blocks; ++i) {
    blocks.push_back(std::make_shared<BasicBlock>(out_channels, out_channels, 1,
                                                  bn_eps, bn_momentum));
  }
  return std::make_shared<nn::Sequential>(std::move(blocks));
}

void CifarResNet18::InitWeights(uint32_t seed) {
  std::mt19937 gen(seed);
  Apply([&gen](nn::Module *m) {
    if (m->type() == nn::Conv2d::kType) {
      nn::init::KaimingNormal(
          *m->mutable_parameter(nn::Conv2d::kParamWeightName), 0.0f,
          nn::init::KaimingMode::kFanOut, nn::init::NonLinearityType::kReLU,
          gen);
      gen.discard(1);
    } else if (m->type() == nn::BatchNorm2d::kType) {
      if (m->has_parameter(nn::BatchNorm2d::kParamWeightName)) {
        nn::init::Ones(
            *m->mutable_parameter(nn::BatchNorm2d::kParamWeightName));
        nn::init::Zeros(*m->mutable_parameter(nn::BatchNorm2d::kParamBiasName));
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> CifarResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto x = (*modules_["conv1"])(input_tensors);
  const bool allow_fusion =
      !utils::GlobalModuleHookRegistry::Instance().HasModuleBackwardHooks() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
  auto &bn1_mod = modules_["bn1"];
  auto &relu_mod = modules_["relu"];
  if (allow_fusion && !bn1_mod->HasLocalHooks() && !relu_mod->HasLocalHooks()) {
    if (auto *bn1 = dynamic_cast<nn::BatchNorm2d *>(bn1_mod.get())) {
      x = bn1->ForwardWithAct(x, autograd::BatchNormAct::kReLU);
    } else {
      x = (*bn1_mod)(x);
      x = (*relu_mod)(x);
    }
  } else {
    x = (*bn1_mod)(x);
    x = (*relu_mod)(x);
  }
  x = (*modules_["layer1"])(x);
  x = (*modules_["layer2"])(x);
  x = (*modules_["layer3"])(x);
  x = (*modules_["layer4"])(x);
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  x = CastToFloat32IfNeeded(x);
  return (*modules_["fc"])(x);
}

InvertedResidual::InvertedResidual(int64_t in_channels, int64_t out_channels,
                                   int64_t stride, int64_t expand_ratio,
                                   float bn_eps, float bn_momentum)
    : CloneableModule(kType),
      use_res_connect_(stride == 1 && in_channels == out_channels) {
  const int64_t hidden_dim = in_channels * expand_ratio;
  std::vector<std::shared_ptr<nn::Module>> layers;

  if (expand_ratio != 1) {
    layers.push_back(std::make_shared<nn::Conv2d>(
        in_channels, hidden_dim, /*kernel_size=*/1, /*stride=*/1,
        /*padding=*/0, /*dilation=*/1, /*groups=*/1, /*bias=*/false));
    layers.push_back(
        std::make_shared<nn::BatchNorm2d>(hidden_dim, bn_eps, bn_momentum));
    layers.push_back(std::make_shared<nn::ReLU6>());
  }

  // Depthwise 3x3 convolution (groups == hidden_dim)
  layers.push_back(std::make_shared<nn::Conv2d>(
      hidden_dim, hidden_dim, /*kernel_size=*/3, /*stride=*/stride,
      /*padding=*/1, /*dilation=*/1, /*groups=*/hidden_dim, /*bias=*/false));
  layers.push_back(
      std::make_shared<nn::BatchNorm2d>(hidden_dim, bn_eps, bn_momentum));
  layers.push_back(std::make_shared<nn::ReLU6>());

  // Pointwise 1x1 linear projection
  layers.push_back(std::make_shared<nn::Conv2d>(
      hidden_dim, out_channels, /*kernel_size=*/1, /*stride=*/1, /*padding=*/0,
      /*dilation=*/1, /*groups=*/1, /*bias=*/false));
  layers.push_back(
      std::make_shared<nn::BatchNorm2d>(out_channels, bn_eps, bn_momentum));

  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto x = input_tensors[0];
  auto out = (*modules_["conv"])({x})[0];
  if (use_res_connect_) {
    return {x + out};
  }
  return {out};
}

CifarMobileNetV2::CifarMobileNetV2(int64_t num_classes, float width_mult,
                                   float bn_eps, float bn_momentum,
                                   uint32_t init_seed)
    : CloneableModule(kType) {
  int64_t input_channel = MakeDivisible(32.0f * width_mult, 8);
  const int64_t last_channel =
      MakeDivisible(1280.0f * std::max(1.0f, width_mult), 8);

  std::vector<std::shared_ptr<nn::Module>> features;

  // Stem: 3x3 stride=1 for CIFAR-10 32x32 resolution
  {
    std::vector<std::shared_ptr<nn::Module>> stem;
    stem.push_back(std::make_shared<nn::Conv2d>(
        3, input_channel, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
        /*dilation=*/1, /*groups=*/1, /*bias=*/false));
    stem.push_back(
        std::make_shared<nn::BatchNorm2d>(input_channel, bn_eps, bn_momentum));
    stem.push_back(std::make_shared<nn::ReLU6>());
    features.push_back(std::make_shared<nn::Sequential>(std::move(stem)));
  }

  // Matches example/cifar10/model_config.json inverted_residual_setting
  const std::array<std::array<int64_t, 4>, 7> setting = {{
      {1, 16, 1, 1},
      {6, 24, 2, 1},
      {6, 32, 3, 2},
      {6, 64, 4, 2},
      {6, 96, 3, 1},
      {6, 160, 3, 2},
      {6, 320, 1, 1},
  }};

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
          input_channel, output_channel, stride, t, bn_eps, bn_momentum));
      input_channel = output_channel;
    }
  }

  // Final 1x1 expansion conv -> last_channel
  {
    std::vector<std::shared_ptr<nn::Module>> tail;
    tail.push_back(std::make_shared<nn::Conv2d>(
        input_channel, last_channel, /*kernel_size=*/1, /*stride=*/1,
        /*padding=*/0, /*dilation=*/1, /*groups=*/1, /*bias=*/false));
    tail.push_back(
        std::make_shared<nn::BatchNorm2d>(last_channel, bn_eps, bn_momentum));
    tail.push_back(std::make_shared<nn::ReLU6>());
    features.push_back(std::make_shared<nn::Sequential>(std::move(tail)));
  }

  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["classifier"] =
      std::make_shared<nn::Linear>(last_channel, num_classes, /*bias=*/true);

  InitWeights(init_seed);
}

void CifarMobileNetV2::InitWeights(uint32_t seed) {
  std::mt19937 gen(seed);
  Apply([&gen](nn::Module *m) {
    if (m->type() == nn::Conv2d::kType) {
      nn::init::KaimingNormal(
          *m->mutable_parameter(nn::Conv2d::kParamWeightName), 0.0f,
          nn::init::KaimingMode::kFanOut, nn::init::NonLinearityType::kReLU,
          gen);
      gen.discard(1);
    } else if (m->type() == nn::BatchNorm2d::kType) {
      if (m->has_parameter(nn::BatchNorm2d::kParamWeightName)) {
        nn::init::Ones(
            *m->mutable_parameter(nn::BatchNorm2d::kParamWeightName));
        nn::init::Zeros(*m->mutable_parameter(nn::BatchNorm2d::kParamBiasName));
      }
    } else if (m->type() == nn::Linear::kType) {
      nn::init::Normal(*m->mutable_parameter(nn::Linear::kParamWeightName),
                       0.0f, 0.01f, gen);
      gen.discard(1);
      if (m->has_parameter(nn::Linear::kParamBiasName)) {
        nn::init::Zeros(*m->mutable_parameter(nn::Linear::kParamBiasName));
      }
    }
  });
}

std::vector<std::shared_ptr<Tensor>> CifarMobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto x = (*modules_["features"])(input_tensors);
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  x = CastToFloat32IfNeeded(x);
  return (*modules_["classifier"])(x);
}

std::shared_ptr<nn::Module> BuildCifarModel(const std::string &model_name,
                                            int64_t num_classes,
                                            float width_mult,
                                            uint32_t init_seed) {
  if (model_name == "resnet18") {
    return std::make_shared<CifarResNet18>(num_classes, 1e-5f, 0.1f, init_seed);
  }
  if (model_name == "mobilenetv2") {
    return std::make_shared<CifarMobileNetV2>(num_classes, width_mult, 1e-5f,
                                              0.1f, init_seed);
  }
  LOG(FATAL) << "Unsupported CIFAR-10 model: " << model_name
             << " (expected resnet18|mobilenetv2)";
  return nullptr;
}

}  // namespace infini_train::vision
