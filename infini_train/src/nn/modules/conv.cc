#include "infini_train/include/nn/modules/conv.h"

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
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
               int64_t dilation, Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_GT(kernel_size, 0);
  CHECK_GT(stride, 0);
  CHECK_GT(groups, 0);
  CHECK_GT(dilation, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;

  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_channels, in_channels / groups, kernel_size,
                               kernel_size},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::Conv2d>(stride_, padding_, dilation_,
                                            groups_)
      ->Apply(bias_
                  ? std::vector<
                        std::shared_ptr<Tensor>>{input_tensors[0],
                                                 parameters_[kParamWeightName],
                                                 parameters_[kParamBiasName]}
                  : std::vector<std::shared_ptr<Tensor>>{
                        input_tensors[0], parameters_[kParamWeightName]});
}

bool Conv2d::has_bias() const { return bias_; }

int64_t Conv2d::out_channels() const { return out_channels_; }

void Conv2d::ResetParameters() {
  init::KaimingUniform(parameters_[kParamWeightName], sqrt(5.0f));
  if (bias_) {
    const auto [fan_in, _] =
        init::CalculateFanInAndFanOut(parameters_[kParamWeightName]);
    const float bound = fan_in > 0 ? 1.0 / sqrt(fan_in) : 0.0;
    init::Uniform(parameters_[kParamBiasName], -bound, bound);
  }
}
}  // namespace infini_train::nn
