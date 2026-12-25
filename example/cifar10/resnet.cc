#include "example/cifar10/resnet.h"

#include <stdint.h>

#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example {
namespace {
using Layers = std::vector<std::shared_ptr<nn::Module>>;
using Tensors = std::vector<std::shared_ptr<Tensor>>;

std::shared_ptr<nn::Conv2d> Conv(int64_t input, int64_t output, int64_t kernel,
                                 int64_t stride, int64_t padding,
                                 Device device) {
  return std::make_shared<nn::Conv2d>(input, output, kernel, stride, padding, 1,
                                      false, device);
}

std::shared_ptr<nn::BatchNorm2d> Norm(int64_t channels, Device device) {
  return std::make_shared<nn::BatchNorm2d>(channels, 1e-5f, 0.1f, true, device);
}

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t input, int64_t output, int64_t stride, Device device)
      : CloneableModule("CIFARBasicBlock") {
    device_ = device;
    modules_["main"] = std::make_shared<nn::Sequential>(
        Layers{Conv(input, output, 3, stride, 1, device), Norm(output, device),
               std::make_shared<nn::ReLU>(),
               Conv(output, output, 3, 1, 1, device), Norm(output, device)});
    if (stride != 1 || input != output) {
      modules_["projection"] = std::make_shared<nn::Sequential>(Layers{
          Conv(input, output, 1, stride, 0, device), Norm(output, device)});
    }
    modules_["relu"] = std::make_shared<nn::ReLU>();
  }

  Tensors Forward(const Tensors &inputs) override {
    auto main = (*modules_.at("main"))(inputs).front();
    auto projection = modules_.find("projection");
    auto skip = projection == modules_.end()
                    ? inputs.front()
                    : (*projection->second)(inputs).front();
    return (*modules_.at("relu"))({main->Add(skip)});
  }
};
}  // namespace

CIFARResNet18::CIFARResNet18(Device device) : CloneableModule("CIFARResNet18") {
  device_ = device;
  Layers layers{Conv(3, 64, 3, 1, 1, device), Norm(64, device),
                std::make_shared<nn::ReLU>()};
  int64_t input = 64;
  for (const int64_t output : {64, 128, 256, 512}) {
    layers.push_back(std::make_shared<BasicBlock>(
        input, output, input == output ? 1 : 2, device));
    layers.push_back(std::make_shared<BasicBlock>(output, output, 1, device));
    input = output;
  }
  layers.push_back(std::make_shared<nn::AdaptiveAvgPool2d>());
  layers.push_back(std::make_shared<nn::Flatten>());
  layers.push_back(std::make_shared<nn::Linear>(512, 10, true, device));
  modules_["layers"] = std::make_shared<nn::Sequential>(std::move(layers));
}

Tensors CIFARResNet18::Forward(const Tensors &inputs) {
  return (*modules_.at("layers"))(inputs);
}
}  // namespace infini_train::example
