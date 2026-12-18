#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Applies a 2D convolution over an NCHW input tensor [N, C_in, H, W],
// matching torch.nn.Conv2d. Supports standard, grouped, and depthwise
// convolutions; only dilation == {1, 1} is currently supported.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t dilation = 1,
         int64_t groups = 1, bool bias = true, Device device = Device());
  Conv2d(int64_t in_channels, int64_t out_channels,
         std::pair<int64_t, int64_t> kernel_size,
         std::pair<int64_t, int64_t> stride = {1, 1},
         std::pair<int64_t, int64_t> padding = {0, 0},
         std::pair<int64_t, int64_t> dilation = {1, 1}, int64_t groups = 1,
         bool bias = true, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  void ResetParameters();

  int64_t in_channels() const;
  int64_t out_channels() const;
  const std::pair<int64_t, int64_t> &kernel_size() const;
  const std::pair<int64_t, int64_t> &stride() const;
  const std::pair<int64_t, int64_t> &padding() const;
  const std::pair<int64_t, int64_t> &dilation() const;
  int64_t groups() const;
  bool has_bias() const;

 private:
  int64_t in_channels_ = 0;
  int64_t out_channels_ = 0;
  std::pair<int64_t, int64_t> kernel_size_{1, 1};
  std::pair<int64_t, int64_t> stride_{1, 1};
  std::pair<int64_t, int64_t> padding_{0, 0};
  std::pair<int64_t, int64_t> dilation_{1, 1};
  int64_t groups_ = 1;
  bool bias_ = true;
};

}  // namespace infini_train::nn
