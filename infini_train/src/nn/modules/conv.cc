#include "infini_train/include/nn/modules/conv.h"

#include <cmath>
#include <cstdint>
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
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t dilation,
               int64_t groups, bool bias, Device device)
    : Conv2d(in_channels, out_channels, {kernel_size, kernel_size},
             {stride, stride}, {padding, padding}, {dilation, dilation}, groups,
             bias, device) {}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::pair<int64_t, int64_t> kernel_size,
               std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(in_channels_, 0) << "Conv2d: in_channels must be positive";
  CHECK_GT(out_channels_, 0) << "Conv2d: out_channels must be positive";
  CHECK_GT(kernel_size_.first, 0) << "Conv2d: kernel_h must be positive";
  CHECK_GT(kernel_size_.second, 0) << "Conv2d: kernel_w must be positive";
  CHECK_GT(stride_.first, 0) << "Conv2d: stride_h must be positive";
  CHECK_GT(stride_.second, 0) << "Conv2d: stride_w must be positive";
  CHECK_GE(padding_.first, 0) << "Conv2d: padding_h must be non-negative";
  CHECK_GE(padding_.second, 0) << "Conv2d: padding_w must be non-negative";
  CHECK_EQ(dilation_.first, 1) << "Conv2d: only dilation == 1 is supported";
  CHECK_EQ(dilation_.second, 1) << "Conv2d: only dilation == 1 is supported";
  CHECK_GT(groups_, 0) << "Conv2d: groups must be positive";
  CHECK_EQ(in_channels_ % groups_, 0)
      << "Conv2d: in_channels must be divisible by groups";
  CHECK_EQ(out_channels_ % groups_, 0)
      << "Conv2d: out_channels must be divisible by groups";

  device_ = device;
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

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  auto input = EnsureContiguous4D(input_tensors[0], kType);
  auto fn =
      std::make_shared<autograd::Conv2d>(stride_, padding_, dilation_, groups_);
  if (bias_) {
    return fn->Apply({input, parameters_.at(kParamWeightName),
                      parameters_.at(kParamBiasName)});
  }
  return fn->Apply({input, parameters_.at(kParamWeightName)});
}

void Conv2d::ResetParameters() {
  init::KaimingUniform(parameters_.at(kParamWeightName), std::sqrt(5.0f),
                       init::KaimingMode::kFanIn,
                       init::NonLinearityType::kLeakyReLU);
  if (bias_) {
    const auto [fan_in, _] =
        init::CalculateFanInAndFanOut(parameters_.at(kParamWeightName));
    if (fan_in > 0) {
      const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
      init::Uniform(parameters_.at(kParamBiasName), -bound, bound);
    }
  }
}

int64_t Conv2d::in_channels() const { return in_channels_; }

int64_t Conv2d::out_channels() const { return out_channels_; }

const std::pair<int64_t, int64_t> &Conv2d::kernel_size() const {
  return kernel_size_;
}

const std::pair<int64_t, int64_t> &Conv2d::stride() const { return stride_; }

const std::pair<int64_t, int64_t> &Conv2d::padding() const { return padding_; }

const std::pair<int64_t, int64_t> &Conv2d::dilation() const {
  return dilation_;
}

int64_t Conv2d::groups() const { return groups_; }

bool Conv2d::has_bias() const { return bias_; }

}  // namespace infini_train::nn
