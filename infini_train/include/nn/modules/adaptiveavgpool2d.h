#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {
// Adaptive average pooling 2d. No learnable parameters.
// Mirrors torch.nn.AdaptiveAvgPool2d.
//   output_size=1: Global Average Pooling, output (N,C,1,1)
//   output_size>1: adaptive windows per PyTorch formula.
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  explicit AdaptiveAvgPool2d(int64_t output_size,
                             Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t output_size_ = 1;
};
}  // namespace infini_train::nn
