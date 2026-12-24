#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/conv2d_options.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

// FP32 NCHW cross-correlation with unit dilation.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_height,
         int64_t kernel_width, bool bias = true, Device device = Device());
  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_height,
         int64_t kernel_width, Conv2dOptions options, bool bias = true,
         Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  Conv2dOptions options_;
};

}  // namespace infini_train::nn
