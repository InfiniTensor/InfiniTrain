#include "infini_train/include/nn/modules/conv2d.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/conv2d.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_height,
               int64_t kernel_width, bool bias, Device device)
    : Conv2d(in_channels, out_channels, kernel_height, kernel_width,
             Conv2dOptions{}, bias, device) {}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_height,
               int64_t kernel_width, Conv2dOptions options, bool bias,
               Device device)
    : CloneableModule(kType), options_(options) {
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_GT(kernel_height, 0);
  CHECK_GT(kernel_width, 0);
  CHECK_GT(options_.stride, 0);
  CHECK_GE(options_.padding, 0);
  CHECK_GT(options_.groups, 0);
  CHECK_EQ(in_channels % options_.groups, 0);
  CHECK_EQ(out_channels % options_.groups, 0);
  device_ = device;

  auto weight = std::make_shared<Tensor>(
                    std::vector<int64_t>{out_channels,
                                         in_channels / options_.groups,
                                         kernel_height, kernel_width},
                    DataType::kFLOAT32, device_)
                    ->RequiresGrad();
  init::KaimingUniform(weight, std::sqrt(5.0f));
  parameters_[kParamWeightName] = weight;

  if (bias) {
    const auto [fan_in, fan_out] = init::CalculateFanInAndFanOut(weight);
    const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
    auto bias_tensor =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    init::Uniform(bias_tensor, -bound, bound);
    parameters_[kParamBiasName] = bias_tensor;
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  std::vector<std::shared_ptr<Tensor>> operands{
      inputs[0], parameters_.at(kParamWeightName)};
  if (const auto bias = parameters_.find(kParamBiasName);
      bias != parameters_.end()) {
    operands.push_back(bias->second);
  }
  return std::make_shared<autograd::Conv2d>(options_)->Apply(operands);
}

}  // namespace infini_train::nn
