#include "example/cifar10/basic_block.h"

#include <string>
#include <unordered_map>

#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/relu.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
BasicBlock::BasicBlock(int64_t in, int64_t out, int64_t stride, Device device)
    : CloneableModule("BasicBlock") {
  device_ = device;
  modules_["conv1"] =
      std::make_shared<nn::Conv2d>(in, out, 3, stride, 1, 1, false, device);
  modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(out, 1e-5, 0.1f, device);
  modules_["conv2"] =
      std::make_shared<nn::Conv2d>(out, out, 3, 1, 1, 1, false, device);
  modules_["bn2"] = std::make_shared<nn::BatchNorm2d>(out, 1e-5, 0.1f, device);
  modules_["relu"] = std::make_shared<nn::ReLU>();
  if (in != out || stride != 1) {
    modules_["projection"] =
        std::make_shared<nn::Conv2d>(in, out, 1, stride, 0, 1, false, device);
    modules_["projection_bn"] =
        std::make_shared<nn::BatchNorm2d>(out, 1e-5, 0.1f, device);
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>>& inputs) {
  auto main = (*modules_.at("conv1"))(inputs);
  main = (*modules_.at("bn1"))(main);
  main = (*modules_.at("relu"))(main);
  main = (*modules_.at("conv2"))(main);
  main = (*modules_.at("bn2"))(main);
  auto skip = inputs;
  if (modules_.contains("projection")) {
    skip = (*modules_.at("projection"))(skip);
    skip = (*modules_.at("projection_bn"))(skip);
  }
  return (*modules_.at("relu"))({main[0]->Add(skip[0])});
}
}  // namespace infini_train::cifar10
