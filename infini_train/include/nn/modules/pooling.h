#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  MaxPool2d(int64_t kernel_size, int64_t stride = -1, int64_t padding = 0,
            int64_t dilation = 1, bool ceil_mode = false);
  MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
            std::pair<int64_t, int64_t> stride = {-1, -1},
            std::pair<int64_t, int64_t> padding = {0, 0},
            std::pair<int64_t, int64_t> dilation = {1, 1},
            bool ceil_mode = false);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  const std::pair<int64_t, int64_t> kernel_size_;
  const std::pair<int64_t, int64_t> stride_;
  const std::pair<int64_t, int64_t> padding_;
  const std::pair<int64_t, int64_t> dilation_;
  const bool ceil_mode_ = false;
};

class AvgPool2d : public CloneableModule<AvgPool2d> {
 public:
  static constexpr char kType[] = "AvgPool2d";

  AvgPool2d(int64_t kernel_size, int64_t stride = -1, int64_t padding = 0,
            bool ceil_mode = false, bool count_include_pad = true);
  AvgPool2d(std::pair<int64_t, int64_t> kernel_size,
            std::pair<int64_t, int64_t> stride = {-1, -1},
            std::pair<int64_t, int64_t> padding = {0, 0},
            bool ceil_mode = false, bool count_include_pad = true);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  const std::pair<int64_t, int64_t> kernel_size_;
  const std::pair<int64_t, int64_t> stride_;
  const std::pair<int64_t, int64_t> padding_;
  const bool ceil_mode_ = false;
  const bool count_include_pad_ = true;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  explicit AdaptiveAvgPool2d(int64_t output_size = 1);
  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  const std::pair<int64_t, int64_t> output_size_;
};
}  // namespace infini_train::nn
