#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
            std::optional<std::pair<int64_t, int64_t>> stride = std::nullopt,
            std::pair<int64_t, int64_t> padding = {0, 0},
            std::pair<int64_t, int64_t> dilation = {1, 1},
            bool ceil_mode = false);

  explicit MaxPool2d(int64_t kernel_size,
                     std::optional<int64_t> stride = std::nullopt,
                     int64_t padding = 0, int64_t dilation = 1,
                     bool ceil_mode = false);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  std::pair<int64_t, int64_t> kernel_size() const;
  std::pair<int64_t, int64_t> stride() const;
  std::pair<int64_t, int64_t> padding() const;
  std::pair<int64_t, int64_t> dilation() const;
  bool ceil_mode() const;

 private:
  std::pair<int64_t, int64_t> kernel_size_{1, 1};
  std::pair<int64_t, int64_t> stride_{1, 1};
  std::pair<int64_t, int64_t> padding_{0, 0};
  std::pair<int64_t, int64_t> dilation_{1, 1};
  bool ceil_mode_ = false;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);
  explicit AdaptiveAvgPool2d(int64_t output_size);
  AdaptiveAvgPool2d(int64_t output_h, int64_t output_w);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  std::pair<int64_t, int64_t> output_size() const;

 private:
  std::pair<int64_t, int64_t> output_size_{1, 1};
};

}  // namespace infini_train::nn
