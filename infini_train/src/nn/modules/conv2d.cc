#include "infini_train/include/nn/modules/conv2d.h"

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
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
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(groups, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;
  auto weight = std::make_shared<Tensor>(
                    std::vector<int64_t>{out_channels, in_channels / groups,
                                         kernel_size, kernel_size},
                    DataType::kFLOAT32, device)
                    ->RequiresGrad();
  parameters_[kParamWeightName] = weight;
  init::KaimingUniform(weight, std::sqrt(5.0f));
  if (bias_) {
    auto bias_tensor =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                 DataType::kFLOAT32, device)
            ->RequiresGrad();
    parameters_[kParamBiasName] = bias_tensor;
    const float bound =
        1.0f / std::sqrt(static_cast<float>(in_channels / groups * kernel_size *
                                            kernel_size));
    init::Uniform(bias_tensor, -bound, bound);
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto fn = std::make_shared<autograd::Conv2d>(stride_, padding_, groups_);
  if (bias_)
    return fn->Apply({inputs[0], parameters_.at(kParamWeightName),
                      parameters_.at(kParamBiasName)});
  return fn->Apply({inputs[0], parameters_.at(kParamWeightName)});
}

bool Conv2d::has_bias() const { return bias_; }
}  // namespace infini_train::nn
