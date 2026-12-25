#include "example/cifar10/mobilenetv2.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/modules/adaptiveavgpool2d.h"
#include "infini_train/include/nn/modules/add.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/relu6.h"

namespace nn = infini_train::nn;
using TensorPtr = std::shared_ptr<infini_train::Tensor>;

// ---------------------------------------------------------------------------
// ConvBNReLU: Conv2d + BatchNorm2d + ReLU6
// ---------------------------------------------------------------------------
class ConvBNReLU : public nn::Module {
 public:
  ConvBNReLU(int64_t in_planes, int64_t out_planes, int64_t kernel_size,
             int64_t stride, int64_t groups) {
    int64_t padding = (kernel_size - 1) / 2;
    modules_["conv"] = std::make_shared<nn::Conv2d>(
        in_planes, out_planes, std::vector<int64_t>{kernel_size, kernel_size},
        stride, padding, groups, /*bias=*/false);
    modules_["bn"] = std::make_shared<nn::BatchNorm2d>(out_planes);
    modules_["relu6"] = std::make_shared<nn::ReLU6>();
  }

  std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &x) override {
    auto out = (*modules_["conv"])(x);
    out = (*modules_["bn"])(out);
    out = (*modules_["relu6"])(out);
    return out;
  }
};

// ---------------------------------------------------------------------------
// InvertedResidual: Expand(1x1) → Depthwise(3x3) → Project(1x1, no activation)
// Residual when stride==1 && in==out.
// ---------------------------------------------------------------------------
class InvertedResidual : public nn::Module {
 public:
  InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                   int64_t expand_ratio) {
    stride_ = stride;
    use_res_connect_ = (stride == 1 && inp == oup);
    int64_t hidden_dim = inp * expand_ratio;

    if (expand_ratio != 1) {
      // Expand: 1x1 pointwise
      modules_["expand"] = std::make_shared<ConvBNReLU>(
          inp, hidden_dim, /*kernel_size=*/1, /*stride=*/1, /*groups=*/1);
    }
    // Depthwise: 3x3, groups=hidden_dim
    modules_["depthwise"] =
        std::make_shared<ConvBNReLU>(hidden_dim, hidden_dim, /*kernel_size=*/3,
                                     stride, /*groups=*/hidden_dim);
    // Project: 1x1 pointwise, no activation
    modules_["project_conv"] = std::make_shared<nn::Conv2d>(
        hidden_dim, oup, std::vector<int64_t>{1, 1}, /*stride=*/1,
        /*padding=*/0,
        /*groups=*/1, /*bias=*/false);
    modules_["project_bn"] = std::make_shared<nn::BatchNorm2d>(oup);
    modules_["add"] = std::make_shared<nn::Add>();
  }

  std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &x) override {
    CHECK_EQ(x.size(), 1);
    auto out = x;
    if (modules_.count("expand")) {
      out = (*modules_["expand"])(out);
    }
    out = (*modules_["depthwise"])(out);
    out = (*modules_["project_conv"])(out);
    out = (*modules_["project_bn"])(out);

    if (use_res_connect_) {
      out = (*modules_["add"])({out[0], x[0]});
    }
    return out;
  }

 private:
  int64_t stride_ = 1;
  bool use_res_connect_ = false;
};

// ---------------------------------------------------------------------------
// Helper: build a sequence of InvertedResidual blocks
// ---------------------------------------------------------------------------
static std::shared_ptr<nn::Module> MakeInvertedResidualStage(
    int64_t inp, int64_t oup, int64_t stride, int64_t expand_ratio,
    int64_t num_blocks) {
  std::vector<std::shared_ptr<nn::Module>> blocks;
  for (int64_t i = 0; i < num_blocks; ++i) {
    int64_t s = (i == 0) ? stride : 1;
    blocks.push_back(
        std::make_shared<InvertedResidual>(inp, oup, s, expand_ratio));
    inp = oup;  // subsequent blocks have inp == oup
  }
  return std::make_shared<nn::Sequential>(std::move(blocks));
}

// ---------------------------------------------------------------------------
// MobileNetV2
// Config: (expand_ratio, out_planes, num_blocks, stride)
// ---------------------------------------------------------------------------
MobileNetV2::MobileNetV2() {
  int64_t input_channel = 32;
  int64_t last_channel = 1280;

  // Stem: Conv(3,32,3,s=1,p=1) + BN + ReLU6  (stride=1 for CIFAR-10)
  modules_["stem"] = std::make_shared<ConvBNReLU>(
      3, input_channel, /*kernel_size=*/3, /*stride=*/1, /*groups=*/1);

  // InvertedResidual stages
  // Config table: (t, c, n, s)
  struct StageCfg {
    int64_t t, c, n, s;
  };
  std::vector<StageCfg> cfg = {
      {1, 16, 1, 1}, {6, 24, 2, 2},  {6, 32, 3, 2},  {6, 64, 4, 2},
      {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1},
  };

  std::string stage_name;
  for (size_t i = 0; i < cfg.size(); ++i) {
    stage_name = "stage" + std::to_string(i);
    modules_[stage_name] = MakeInvertedResidualStage(
        input_channel, cfg[i].c, cfg[i].s, cfg[i].t, cfg[i].n);
    input_channel = cfg[i].c;
  }

  // Tail: Conv(input_channel, 1280, 1) + BN + ReLU6
  modules_["tail"] = std::make_shared<ConvBNReLU>(input_channel, last_channel,
                                                  /*kernel_size=*/1,
                                                  /*stride=*/1, /*groups=*/1);

  // Classifier head
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>();
  modules_["fc"] = std::make_shared<nn::Linear>(last_channel, 10);
}

std::vector<TensorPtr> MobileNetV2::Forward(const std::vector<TensorPtr> &x) {
  CHECK_EQ(x.size(), 1);
  auto out = (*modules_["stem"])(x);
  for (int i = 0; i < 7; ++i) {
    out = (*modules_["stage" + std::to_string(i)])(out);
  }
  out = (*modules_["tail"])(out);
  out = (*modules_["avgpool"])(out);  // (N,1280,1,1)
  out = (*modules_["flatten"])(out);  // (N,1280)
  out = (*modules_["fc"])(out);       // (N,10)
  return out;
}
