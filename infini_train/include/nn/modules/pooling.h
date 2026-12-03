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
  explicit MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding);
  explicit MaxPool2d(std::pair<int64_t, int64_t> kernel);
  MaxPool2d(std::pair<int64_t, int64_t> kernel,
            std::pair<int64_t, int64_t> stride);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  std::pair<int64_t, int64_t> kernel_;
  std::pair<int64_t, int64_t> stride_;
  std::pair<int64_t, int64_t> padding_;
};
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  std::pair<int64_t, int64_t> output_size_;
};
}  // namespace infini_train::nn
