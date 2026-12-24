#pragma once

#include <stdint.h>

#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {
// 2-D convolution over NCHW tensors.
//
// Semantics follow torch.nn.Conv2d so that weights exported from PyTorch can be
// loaded without any remapping:
//
//   input  [N, in_channels, H, W]
//   weight [out_channels, in_channels / groups, kernel_h, kernel_w]
//   bias   [out_channels] (optional)
//   output [N, out_channels, H_out, W_out]
//
//   H_out = (H + 2 * padding_h - kernel_h) / stride_h + 1
//
// MVP scope (see the 2026 autumn contest statement): dilation is fixed to 1,
// padding is symmetric per dimension, and only floating point activations are
// supported. Tensor does not track strides yet (IsContiguous() always returns
// true and Contiguous() is a no-op), so a genuinely strided view is out of
// scope until view/stride support lands; the MVP relies on the framework
// producing contiguous NCHW tensors.
//
// Interface commitment: the parameter names and layouts above are a semantic
// promise shared with the PyTorch alignment scripts and must not change. How a
// kernel lowers the convolution (im2col + GEMM, cuDNN, Winograd, direct) is an
// implementation choice and is deliberately absent from this interface.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";

  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels,
         std::pair<int64_t, int64_t> kernel_size,
         std::pair<int64_t, int64_t> stride = std::pair<int64_t, int64_t>(1, 1),
         std::pair<int64_t, int64_t> padding = std::pair<int64_t, int64_t>(0,
                                                                           0),
         bool bias = true, int64_t groups = 1, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  bool has_bias() const;

  int64_t in_channels() const;
  int64_t out_channels() const;
  int64_t groups() const;
  std::pair<int64_t, int64_t> kernel_size() const;
  std::pair<int64_t, int64_t> stride() const;
  std::pair<int64_t, int64_t> padding() const;

 private:
  void ResetParameters();

  int64_t in_channels_ = 0;
  int64_t out_channels_ = 0;
  int64_t groups_ = 1;
  std::pair<int64_t, int64_t> kernel_size_{1, 1};
  std::pair<int64_t, int64_t> stride_{1, 1};
  std::pair<int64_t, int64_t> padding_{0, 0};
  bool bias_ = true;
};
}  // namespace infini_train::nn
