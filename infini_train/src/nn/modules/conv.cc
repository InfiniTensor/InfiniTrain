#include "infini_train/include/nn/modules/conv.h"

#include <cmath>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::pair<int64_t, int64_t> kernel_size,
               std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding, bool bias, int64_t groups,
               Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      groups_(groups),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      bias_(bias) {
  CHECK_GT(in_channels_, 0);
  CHECK_GT(out_channels_, 0);
  CHECK_GT(groups_, 0);
  CHECK_EQ(in_channels_ % groups_, 0)
      << "in_channels must be divisible by groups";
  CHECK_EQ(out_channels_ % groups_, 0)
      << "out_channels must be divisible by groups";
  CHECK_GT(kernel_size_.first, 0);
  CHECK_GT(kernel_size_.second, 0);
  CHECK_GT(stride_.first, 0);
  CHECK_GT(stride_.second, 0);
  CHECK_GE(padding_.first, 0);
  CHECK_GE(padding_.second, 0);

  device_ = device;

  // Same layout as torch.nn.Conv2d.weight: [out, in / groups, kh, kw].
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_channels_, in_channels_ / groups_,
                               kernel_size_.first, kernel_size_.second},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias_) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  ResetParameters();
}

void Conv2d::ResetParameters() {
  // Mirrors torch.nn.Conv2d.reset_parameters():
  //   init.kaiming_uniform_(weight, a = sqrt(5))
  //   fan_in = in_channels / groups * kh * kw
  //   bias ~ U(-1 / sqrt(fan_in), 1 / sqrt(fan_in))
  init::KaimingUniform(parameters_.at(kParamWeightName), std::sqrt(5.0f),
                       init::KaimingMode::kFanIn,
                       init::NonLinearityType::kLeakyReLU);

  if (bias_) {
    const auto fan_in = static_cast<float>(
        in_channels_ / groups_ * kernel_size_.first * kernel_size_.second);
    const auto bound = 1.0f / std::sqrt(fan_in);
    init::Uniform(parameters_.at(kParamBiasName), -bound, bound);
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);

  std::vector<std::shared_ptr<Tensor>> inputs{input_tensors[0],
                                              parameters_.at(kParamWeightName)};
  if (bias_) {
    inputs.push_back(parameters_.at(kParamBiasName));
  }

  return std::make_shared<autograd::Conv2d>(
             std::vector<int64_t>{stride_.first, stride_.second},
             std::vector<int64_t>{padding_.first, padding_.second}, groups_)
      ->Apply(inputs);
}

bool Conv2d::has_bias() const { return bias_; }

int64_t Conv2d::in_channels() const { return in_channels_; }

int64_t Conv2d::out_channels() const { return out_channels_; }

int64_t Conv2d::groups() const { return groups_; }

std::pair<int64_t, int64_t> Conv2d::kernel_size() const { return kernel_size_; }

std::pair<int64_t, int64_t> Conv2d::stride() const { return stride_; }

std::pair<int64_t, int64_t> Conv2d::padding() const { return padding_; }
}  // namespace infini_train::nn
