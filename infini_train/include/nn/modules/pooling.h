#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Applies 2D max pooling over an NCHW input tensor [N, C, H, W], matching
// torch.nn.MaxPool2d (padding <= kernel_size / 2, dilation == 1,
// ceil_mode == false).
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  // Sentinel `stride == -1` defaults stride to `kernel_size` (matching
  // PyTorch's default `stride=None`).
  explicit MaxPool2d(int64_t kernel_size, int64_t stride = -1,
                     int64_t padding = 0);
  MaxPool2d(std::array<int64_t, 2> kernel_size, std::array<int64_t, 2> stride,
            std::array<int64_t, 2> padding = {0, 0});

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  const std::array<int64_t, 2> &kernel_size() const;
  const std::array<int64_t, 2> &stride() const;
  const std::array<int64_t, 2> &padding() const;

 private:
  std::array<int64_t, 2> kernel_size_{1, 1};
  std::array<int64_t, 2> stride_{1, 1};
  std::array<int64_t, 2> padding_{0, 0};
};

// Applies 2D adaptive average pooling over an NCHW input tensor [N, C, H, W]
// to produce spatial size (output_h, output_w), matching
// torch.nn.AdaptiveAvgPool2d.
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  explicit AdaptiveAvgPool2d(int64_t output_size);
  explicit AdaptiveAvgPool2d(std::array<int64_t, 2> output_size);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  const std::array<int64_t, 2> &output_size() const;

 private:
  std::array<int64_t, 2> output_size_{1, 1};
};

}  // namespace infini_train::nn
