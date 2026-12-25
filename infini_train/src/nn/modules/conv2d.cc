#include "infini_train/include/nn/modules/conv2d.h"

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/conv2d.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::vector<int64_t> kernel_size, int64_t stride,
               int64_t padding, int64_t groups, bool bias, Device device)
    : CloneableModule(kType),
      bias_(bias),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  device_ = device;
  CHECK_GT(groups, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  const int64_t in_per_group = in_channels / groups;
  // weight layout: (out, in/groups, kH, kW) — same as torch.nn.Conv2d
  std::vector<int64_t> w_dims{out_channels, in_per_group};
  for (auto k : kernel_size) {
    w_dims.push_back(k);
  }
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, device_)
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
  return std::make_shared<autograd::Conv2d>(stride_, padding_, groups_)
      ->Apply(bias_
                  ? std::vector<
                        std::shared_ptr<Tensor>>{input_tensors[0],
                                                 parameters_[kParamWeightName],
                                                 parameters_[kParamBiasName]}
                  : std::vector<std::shared_ptr<Tensor>>{
                        input_tensors[0], parameters_[kParamWeightName]});
}

bool Conv2d::has_bias() const { return bias_; }

void Conv2d::ResetParameters() {
  // Kaiming uniform with a=sqrt(5), same as torch.nn.Conv2d / Linear.
  init::KaimingUniform(parameters_[kParamWeightName], sqrt(5.0f));
  if (bias_) {
    const auto [fan_in, _] =
        init::CalculateFanInAndFanOut(parameters_[kParamWeightName]);
    const float bound = fan_in > 0 ? 1.0 / sqrt(fan_in) : 0.0;
    init::Uniform(parameters_[kParamBiasName], -bound, bound);
  }
}
}  // namespace infini_train::nn
