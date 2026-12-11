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
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : Conv2d(in_channels, out_channels, {kernel_size, kernel_size},
             {stride, stride}, {padding, padding}, groups, bias, device) {}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::pair<int64_t, int64_t> kernel_size,
               std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_h_(kernel_size.first),
      kernel_w_(kernel_size.second),
      stride_h_(stride.first),
      stride_w_(stride.second),
      padding_h_(padding.first),
      padding_w_(padding.second),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(in_channels_, 0) << "Conv2d: in_channels must be > 0";
  CHECK_GT(out_channels_, 0) << "Conv2d: out_channels must be > 0";
  CHECK_GT(kernel_h_, 0) << "Conv2d: kernel_h must be > 0";
  CHECK_GT(kernel_w_, 0) << "Conv2d: kernel_w must be > 0";
  CHECK_GT(stride_h_, 0) << "Conv2d: stride_h must be > 0";
  CHECK_GT(stride_w_, 0) << "Conv2d: stride_w must be > 0";
  CHECK_GE(padding_h_, 0) << "Conv2d: padding_h must be >= 0";
  CHECK_GE(padding_w_, 0) << "Conv2d: padding_w must be >= 0";
  CHECK_GT(groups_, 0) << "Conv2d: groups must be > 0";
  CHECK_EQ(in_channels_ % groups_, 0)
      << "Conv2d: in_channels must be divisible by groups";
  CHECK_EQ(out_channels_ % groups_, 0)
      << "Conv2d: out_channels must be divisible by groups";

  device_ = device;
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_channels_, in_channels_ / groups_, kernel_h_,
                               kernel_w_},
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
  CHECK_EQ(input_tensors.size(), 1U) << "Conv2d expects exactly 1 input";
  auto fn = std::make_shared<autograd::Conv2d>(stride_h_, stride_w_, padding_h_,
                                               padding_w_, groups_);
  return fn->Apply(
      bias_
          ? std::vector<std::shared_ptr<Tensor>>{input_tensors[0],
                                                 parameters_[kParamWeightName],
                                                 parameters_[kParamBiasName]}
          : std::vector<std::shared_ptr<Tensor>>{
                input_tensors[0], parameters_[kParamWeightName]});
}

bool Conv2d::has_bias() const { return bias_; }

int64_t Conv2d::in_channels() const { return in_channels_; }

int64_t Conv2d::out_channels() const { return out_channels_; }

int64_t Conv2d::groups() const { return groups_; }

void Conv2d::ResetParameters() {
  init::KaimingUniform(parameters_[kParamWeightName], std::sqrt(5.0f));
  if (bias_) {
    const auto [fan_in, _] =
        init::CalculateFanInAndFanOut(parameters_[kParamWeightName]);
    const float bound =
        fan_in > 0 ? 1.0f / std::sqrt(static_cast<float>(fan_in)) : 0.0f;
    init::Uniform(parameters_[kParamBiasName], -bound, bound);
  }
}

}  // namespace infini_train::nn
