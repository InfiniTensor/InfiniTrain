#include "infini_train/include/nn/modules/conv.h"

#include <cmath>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/conv2d.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      stride_(stride),
      padding_(padding),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_GT(kernel_size, 0);
  CHECK_GT(groups, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_channels, in_channels / groups, kernel_size,
                               kernel_size},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias_) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  std::vector<std::shared_ptr<Tensor>> inputs{input_tensors[0],
                                              parameters_[kParamWeightName]};
  if (bias_) {
    inputs.push_back(parameters_[kParamBiasName]);
  }
  return std::make_shared<autograd::Conv2d>(stride_, stride_, padding_,
                                            padding_, 1, 1, groups_)
      ->Apply(inputs);
}

void Conv2d::ResetParameters() {
  init::KaimingUniform(parameters_[kParamWeightName], std::sqrt(5.0f));
  if (bias_) {
    const auto [fan_in, _] =
        init::CalculateFanInAndFanOut(parameters_[kParamWeightName]);
    const float bound = fan_in > 0 ? 1.0f / std::sqrt(fan_in) : 0.0f;
    init::Uniform(parameters_[kParamBiasName], -bound, bound);
  }
}

}  // namespace infini_train::nn
