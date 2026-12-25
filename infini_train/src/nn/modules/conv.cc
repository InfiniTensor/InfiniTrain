#include "infini_train/include/nn/modules/conv.h"

#include <cmath>

#include "glog/logging.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_GT(kernel_size, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(groups, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;

  const auto channels_per_group = in_channels / groups;
  const float bound =
      1.0f / (std::sqrt(static_cast<float>(channels_per_group)) * kernel_size);
  parameters_.emplace(kParamWeightName,
                      std::make_shared<Tensor>(
                          std::vector<int64_t>{out_channels, channels_per_group,
                                               kernel_size, kernel_size},
                          DataType::kFLOAT32, device_, true)
                          ->Uniform(-bound, bound));
  if (bias) {
    parameters_.emplace(kParamBiasName, std::make_shared<Tensor>(
                                            std::vector<int64_t>{out_channels},
                                            DataType::kFLOAT32, device_, true)
                                            ->Uniform(-bound, bound));
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  std::vector<std::shared_ptr<Tensor>> inputs{input_tensors.front(),
                                              parameter(kParamWeightName)};
  if (has_parameter(kParamBiasName)) {
    inputs.push_back(parameter(kParamBiasName));
  }
  return std::make_shared<autograd::Conv2d>(stride_, padding_, groups_)
      ->Apply(inputs);
}
}  // namespace infini_train::nn
