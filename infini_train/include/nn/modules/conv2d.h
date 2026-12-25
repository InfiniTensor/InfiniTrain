#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {
// 2D convolution. Mirrors torch.nn.Conv2d for the MVP scope.
//   weight: (out_channels, in_channels/groups, kH, kW)
//   bias:   (out_channels,) or none
//   dilation is fixed to 1.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";

  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels,
         std::vector<int64_t> kernel_size, int64_t stride = 1,
         int64_t padding = 0, int64_t groups = 1, bool bias = true,
         Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  bool has_bias() const;

 private:
  void ResetParameters();
  bool bias_ = true;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
  int64_t groups_ = 1;
};
}  // namespace infini_train::nn
