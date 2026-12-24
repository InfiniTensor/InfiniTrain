#include "infini_train/include/nn/modules/convolution.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/convolution.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : Conv2d(in_channels, out_channels, {kernel_size, kernel_size},
             {stride, stride}, {padding, padding}, groups, bias, device) {}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::array<int64_t, 2> kernel_size,
               std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               int64_t groups, bool bias, Device device)
    : CloneableModule(kType),
      stride_(stride),
      padding_(padding),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_GT(groups, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  for (int axis = 0; axis < 2; ++axis) {
    CHECK_GT(kernel_size[axis], 0);
    CHECK_GT(stride[axis], 0);
    CHECK_GE(padding[axis], 0);
  }
  device_ = device;
  auto weight = std::make_shared<Tensor>(
                    std::vector<int64_t>{out_channels, in_channels / groups,
                                         kernel_size[0], kernel_size[1]},
                    DataType::kFLOAT32, device_)
                    ->RequiresGrad();
  parameters_[kParamWeightName] = weight;
  init::KaimingUniform(weight, std::sqrt(5.0f));
  if (bias_) {
    auto bias_tensor =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    const auto [fan_in, fan_out] = init::CalculateFanInAndFanOut(weight);
    const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
    init::Uniform(bias_tensor, -bound, bound);
    parameters_[kParamBiasName] = bias_tensor;
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  std::vector<std::shared_ptr<Tensor>> arguments{
      inputs[0], parameters_.at(kParamWeightName)};
  if (bias_) {
    arguments.push_back(parameters_.at(kParamBiasName));
  }
  return std::make_shared<autograd::Conv2d>(stride_, padding_, groups_)
      ->Apply(arguments);
}

bool Conv2d::has_bias() const { return bias_; }
}  // namespace infini_train::nn
