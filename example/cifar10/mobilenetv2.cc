#include "example/cifar10/mobilenetv2.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

namespace {
std::shared_ptr<nn::Conv2d> MakeConv(int64_t in, int64_t out, int64_t kernel,
                                     int64_t stride, int64_t groups = 1) {
  return std::make_shared<nn::Conv2d>(
      in, out, std::make_pair(kernel, kernel), std::make_pair(stride, stride),
      std::make_pair(kernel / 2, kernel / 2), /*bias=*/false, groups);
}

using Layers = std::vector<std::shared_ptr<nn::Module>>;

void AddConvBN(Layers &layers, int64_t in, int64_t out, int64_t kernel,
               int64_t stride, int64_t groups, bool activate) {
  layers.push_back(MakeConv(in, out, kernel, stride, groups));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(out));
  if (activate) layers.push_back(std::make_shared<nn::ReLU6>());
}

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int64_t in, int64_t out, int64_t expansion, int64_t stride);
  Tensors Forward(const Tensors &inputs) override;

 private:
  bool residual_;
};

InvertedResidual::InvertedResidual(int64_t in, int64_t out, int64_t expansion,
                                   int64_t stride)
    : CloneableModule("InvertedResidual"), residual_(in == out && stride == 1) {
  Layers layers;
  const auto hidden = in * expansion;
  if (expansion != 1) AddConvBN(layers, in, hidden, 1, 1, 1, true);
  AddConvBN(layers, hidden, hidden, 3, stride, hidden, true);
  AddConvBN(layers, hidden, out, 1, 1, 1, false);
  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

Tensors InvertedResidual::Forward(const Tensors &inputs) {
  auto output = (*modules_.at("conv"))(Tensors{inputs});
  if (residual_) output[0] = output[0] + inputs[0];
  return output;
}
}  // namespace

CifarMobileNetV2::CifarMobileNetV2() : CloneableModule("CifarMobileNetV2") {
  Layers layers;
  AddConvBN(layers, 3, 32, 3, 1, 1, true);
  constexpr int64_t stages[][4] = {{1, 16, 1, 1}, {6, 24, 2, 2}, {6, 32, 3, 2},
                                   {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2},
                                   {6, 320, 1, 1}};
  int64_t in = 32;
  for (const auto &[expansion, out, count, stride] : stages) {
    for (int64_t i = 0; i < count; ++i) {
      layers.push_back(std::make_shared<InvertedResidual>(in, out, expansion,
                                                          i == 0 ? stride : 1));
      in = out;
    }
  }
  AddConvBN(layers, in, 1280, 1, 1, 1, true);
  modules_["features"] = std::make_shared<nn::Sequential>(std::move(layers));
  modules_["avgpool"] =
      std::make_shared<nn::AdaptiveAvgPool2d>(std::make_pair(1, 1));
  modules_["flatten"] = std::make_shared<nn::Flatten>(1);
  modules_["fc"] = std::make_shared<nn::Linear>(1280, 10);
}

Tensors CifarMobileNetV2::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto features = (*modules_.at("features"))(Tensors{inputs});
  features = (*modules_.at("avgpool"))(features);
  features = (*modules_.at("flatten"))(features);
  return (*modules_.at("fc"))(features);
}

}  // namespace infini_train::example::cifar10
