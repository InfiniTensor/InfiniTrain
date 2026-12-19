#include "example/cifar10/resnet18.h"

#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/modules/activations.h"  // Sigmoid etc (not needed)
#include "infini_train/include/nn/modules/add.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/relu.h"
#include "infini_train/include/nn/modules/adaptiveavgpool2d.h"

namespace nn = infini_train::nn;
using TensorPtr = std::shared_ptr<infini_train::Tensor>;

// ---------------------------------------------------------------------------
// BasicBlock: conv3×3(s)+BN+ReLU → conv3×3(1)+BN → (+shortcut) → ReLU
// shortcut = identity when in==out && stride==1, else Conv1×1(s)+BN.
// ---------------------------------------------------------------------------
class BasicBlock : public nn::Module {
 public:
  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride) {
    // conv1: 3×3, stride, padding=1, no bias
    modules_["conv1"] = std::make_shared<nn::Conv2d>(
        in_channels, out_channels, std::vector<int64_t>{3, 3}, stride, /*padding=*/1,
        /*groups=*/1, /*bias=*/false);
    modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out_channels);
    // conv2: 3×3, stride=1, padding=1, no bias
    modules_["conv2"] = std::make_shared<nn::Conv2d>(
        out_channels, out_channels, std::vector<int64_t>{3, 3}, /*stride=*/1, /*padding=*/1,
        /*groups=*/1, /*bias=*/false);
    modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out_channels);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["add"] = std::make_shared<nn::Add>();

    if (stride != 1 || in_channels != out_channels) {
      // projection shortcut: 1×1 conv with stride, no bias, + BN
      modules_["shortcut_conv"] = std::make_shared<nn::Conv2d>(
          in_channels, out_channels, std::vector<int64_t>{1, 1}, stride, /*padding=*/0,
          /*groups=*/1, /*bias=*/false);
      modules_["shortcut_bn"] = std::make_shared<nn::BatchNorm2d>(out_channels);
      has_shortcut_ = true;
    }
  }

  std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &x) override {
    CHECK_EQ(x.size(), 1);
    auto out = (*modules_["conv1"])(x);
    out = (*modules_["bn1"])(out);
    out = (*modules_["relu"])(out);
    out = (*modules_["conv2"])(out);
    out = (*modules_["bn2"])(out);

    std::vector<TensorPtr> identity;
    if (has_shortcut_) {
      auto sc = (*modules_["shortcut_conv"])(x);
      sc = (*modules_["shortcut_bn"])(sc);
      identity = sc;
    } else {
      identity = x;  // residual = input directly
    }

    out = (*modules_["add"])({out[0], identity[0]});
    out = (*modules_["relu"])(out);
    return out;
  }

 private:
  bool has_shortcut_ = false;
};

// ---------------------------------------------------------------------------
// Helper: build a stage of N BasicBlocks as a Sequential
// ---------------------------------------------------------------------------
static std::shared_ptr<nn::Module> MakeStage(int64_t in_channels,
                                              int64_t out_channels,
                                              int64_t stride,
                                              int64_t num_blocks) {
  std::vector<std::shared_ptr<nn::Module>> blocks;
  blocks.push_back(std::make_shared<BasicBlock>(in_channels, out_channels,
                                                 stride));
  for (int64_t i = 1; i < num_blocks; ++i) {
    blocks.push_back(std::make_shared<BasicBlock>(out_channels, out_channels,
                                                    /*stride=*/1));
  }
  return std::make_shared<nn::Sequential>(std::move(blocks));
}

// ---------------------------------------------------------------------------
// ResNet-18
// ---------------------------------------------------------------------------
ResNet18::ResNet18() {
  // stem: Conv2d(3,64,3,s1,p1,no bias)+BN+ReLU → 64×32×32
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      3, 64, std::vector<int64_t>{3, 3}, /*stride=*/1, /*padding=*/1, /*groups=*/1, /*bias=*/false);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(64);
  modules_["relu"] = std::make_shared<nn::ReLU>();

  // 4 stages, each 2 BasicBlocks
  modules_["layer1"] = MakeStage(64, 64, /*stride=*/1, 2);   // 64×32×32
  modules_["layer2"] = MakeStage(64, 128, /*stride=*/2, 2);  // 128×16×16
  modules_["layer3"] = MakeStage(128, 256, /*stride=*/2, 2); // 256×8×8
  modules_["layer4"] = MakeStage(256, 512, /*stride=*/2, 2); // 512×4×4

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>();
  modules_["fc"] = std::make_shared<nn::Linear>(512, 10);
}

std::vector<TensorPtr> ResNet18::Forward(const std::vector<TensorPtr> &x) {
  CHECK_EQ(x.size(), 1);
  auto out = (*modules_["conv1"])(x);
  out = (*modules_["bn1"])(out);
  out = (*modules_["relu"])(out);
  out = (*modules_["layer1"])(out);
  out = (*modules_["layer2"])(out);
  out = (*modules_["layer3"])(out);
  out = (*modules_["layer4"])(out);
  out = (*modules_["avgpool"])(out);   // (N,512,1,1)
  out = (*modules_["flatten"])(out);   // (N,512)
  out = (*modules_["fc"])(out);        // (N,10)
  return out;
}
