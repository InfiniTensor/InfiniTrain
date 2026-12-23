#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn::vision {

// Canonical 4D NCHW spatial shape used by vision operators.
struct NCHWShape {
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;
};

// Validated Conv2d tensor geometry (dilation is fixed to 1).
struct Conv2dShape {
  NCHWShape input;
  int64_t out_channels = 0;
  int64_t kernel_h = 0;
  int64_t kernel_w = 0;
  int64_t out_h = 0;
  int64_t out_w = 0;
  int64_t in_channels_per_group = 0;
  int64_t out_channels_per_group = 0;
};

// Framework-level contiguity boundary for vision operators: materialize
// non-contiguous inputs via Tensor::Contiguous() before kernel dispatch.
std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &tensor);

// Validate a 4D NCHW input tensor and extract its dimensions.
NCHWShape ValidateNCHWInput(const std::shared_ptr<Tensor> &input,
                            std::string_view op_name);

// Compute Conv2d spatial output size for dilation = 1.
std::pair<int64_t, int64_t> ComputeConv2dOutputHW(
    int64_t in_h, int64_t in_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    std::string_view op_name = "Conv2d");

// Validate Conv2d input/weight/bias shapes, devices, dtypes, and grouping.
Conv2dShape ValidateConv2dInputs(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &weight,
                                 const std::shared_ptr<Tensor> &bias,
                                 int64_t stride_h, int64_t stride_w,
                                 int64_t padding_h, int64_t padding_w,
                                 int64_t groups,
                                 std::string_view op_name = "Conv2d");

// Compute MaxPool2d / AvgPool2d spatial output size (floor mode, dilation = 1).
std::pair<int64_t, int64_t> ComputePool2dOutputHW(
    int64_t in_h, int64_t in_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    std::string_view op_name = "Pool2d");

// Validate AdaptiveAvgPool2d target spatial dimensions.
void ValidateAdaptivePool2dOutputSize(
    int64_t out_h, int64_t out_w,
    std::string_view op_name = "AdaptiveAvgPool2d");

// Runtime dispatch mode when built with USE_CUDNN_VISION=ON.
enum class CudnnVisionMode {
  kOff = 0,
  kDeterministic = 1,
  kFast = 2,
};

// Parse an INFINI_CUDNN_VISION setting ("0"/"off"/"native",
// "1"/"on"/"deterministic", or "fast"/"nondet"). Defaults to kDeterministic
// for empty or unrecognized values to preserve strict alignment defaults.
CudnnVisionMode ParseCudnnVisionMode(std::string_view value);

// Cached runtime cuDNN vision mode parsed from INFINI_CUDNN_VISION.
CudnnVisionMode GetCudnnVisionMode();

}  // namespace infini_train::nn::vision
