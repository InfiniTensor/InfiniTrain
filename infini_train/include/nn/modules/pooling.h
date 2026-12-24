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

  explicit MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding);
  explicit MaxPool2d(std::pair<int64_t, int64_t> kernel);
  MaxPool2d(std::pair<int64_t, int64_t> kernel,
            std::pair<int64_t, int64_t> stride);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

  std::pair<int64_t, int64_t> kernel_size() const;
  std::pair<int64_t, int64_t> stride() const;
  std::pair<int64_t, int64_t> padding() const;

 private:
  std::pair<int64_t, int64_t> kernel_;
  std::pair<int64_t, int64_t> stride_;
  std::pair<int64_t, int64_t> padding_;
};
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

  std::pair<int64_t, int64_t> output_size() const;

 private:
  std::pair<int64_t, int64_t> output_size_;
};
}  // namespace infini_train::nn
