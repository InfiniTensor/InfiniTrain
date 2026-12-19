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
// 2D max pooling. No learnable parameters.
// Mirrors torch.nn.MaxPool2d for the MVP scope.
//   kernel_size: (kH, kW) or {k} for square
//   stride: defaults to kernel_size when 0
//   padding: zero-padding on H and W
//   dilation is fixed to 1.
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  MaxPool2d(std::vector<int64_t> kernel_size, int64_t stride = 0,
            int64_t padding = 0, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t kH_ = 1;
  int64_t kW_ = 1;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
};
}  // namespace infini_train::nn
