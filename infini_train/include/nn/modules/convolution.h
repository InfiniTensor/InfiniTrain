#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t groups = 1,
         bool bias = true, Device device = Device());
  Conv2d(int64_t in_channels, int64_t out_channels,
         std::array<int64_t, 2> kernel_size,
         std::array<int64_t, 2> stride = {1, 1},
         std::array<int64_t, 2> padding = {0, 0}, int64_t groups = 1,
         bool bias = true, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  bool has_bias() const;

 private:
  std::array<int64_t, 2> stride_;
  std::array<int64_t, 2> padding_;
  int64_t groups_;
  bool bias_;
};
}  // namespace infini_train::nn
