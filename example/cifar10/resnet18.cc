#include "example/cifar10/resnet18.h"

#include <unordered_map>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/relu.h"

#include "example/cifar10/basic_block.h"

namespace infini_train::cifar10 {
ResNet18::ResNet18(Device device) : CloneableModule("ResNet18") {
  device_ = device;
  modules_["conv1"] =
      std::make_shared<nn::Conv2d>(3, 64, 3, 1, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(64, 1e-5, 0.1f, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  int in = 64;
  for (int stage = 1; stage <= 4; ++stage) {
    int out = 64 << (stage - 1);
    for (int block = 0; block < 2; ++block) {
      auto name = "layer" + std::to_string(stage) + "." + std::to_string(block);
      modules_[name] =
          std::make_shared<BasicBlock>(in, out, in == out ? 1 : 2, device);
      in = out;
    }
  }
  modules_["fc"] = std::make_shared<nn::Linear>(512, 10, true, device);
}
std::vector<ResNet18::Ptr> ResNet18::Forward(const std::vector<Ptr> &inputs) {
  return {ForwardObserved(inputs.at(0), {})};
}
ResNet18::Ptr ResNet18::ForwardObserved(const Ptr &input,
                                        const Observer &observe) {
  auto x = (*modules_.at("conv1"))({input});
  x = (*modules_.at("bn1"))(x);
  x = (*modules_.at("relu"))(x);
  if (observe) observe("stem", x[0]);
  for (int stage = 1; stage <= 4; ++stage) {
    auto name = "layer" + std::to_string(stage);
    for (int block = 0; block < 2; ++block)
      x = (*modules_.at(name + "." + std::to_string(block)))(x);
    if (observe) observe(name, x[0]);
  }
  auto dims = x[0]->Dims();
  auto pooled = x[0]->View({dims[0], dims[1], dims[2] * dims[3]})->Mean(2);
  if (observe) observe("pool", pooled);
  return (*modules_.at("fc"))({pooled})[0];
}
}  // namespace infini_train::cifar10
