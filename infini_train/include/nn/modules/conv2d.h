#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t groups = 1,
         bool bias = true, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t stride_, padding_, groups_;
};
}  // namespace infini_train::nn
