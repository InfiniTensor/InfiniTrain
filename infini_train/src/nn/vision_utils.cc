#include "infini_train/include/nn/vision_utils.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <string_view>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::vision {

std::shared_ptr<Tensor> EnsureContiguous(
    const std::shared_ptr<Tensor> &tensor) {
  CHECK(tensor != nullptr) << "EnsureContiguous received null tensor";
  if (tensor->IsContiguous()) {
    return tensor;
  }
  return tensor->Contiguous();
}

NCHWShape ValidateNCHWInput(const std::shared_ptr<Tensor> &input,
                            std::string_view op_name) {
  CHECK(input != nullptr) << op_name << ": input tensor must not be null";
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4U)
      << op_name << ": expected 4D NCHW input tensor, got " << dims.size()
      << "D";
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GT(dims[i], 0) << op_name << ": input dim[" << i
                         << "] must be > 0, got " << dims[i];
  }
  return NCHWShape{
      .n = dims[0],
      .c = dims[1],
      .h = dims[2],
      .w = dims[3],
  };
}

std::pair<int64_t, int64_t> ComputeConv2dOutputHW(
    int64_t in_h, int64_t in_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    std::string_view op_name) {
  CHECK_GT(kernel_h, 0) << op_name << ": kernel_h must be > 0";
  CHECK_GT(kernel_w, 0) << op_name << ": kernel_w must be > 0";
  CHECK_GT(stride_h, 0) << op_name << ": stride_h must be > 0";
  CHECK_GT(stride_w, 0) << op_name << ": stride_w must be > 0";
  CHECK_GE(padding_h, 0) << op_name << ": padding_h must be >= 0";
  CHECK_GE(padding_w, 0) << op_name << ": padding_w must be >= 0";

  const int64_t padded_h = in_h + 2 * padding_h;
  const int64_t padded_w = in_w + 2 * padding_w;
  CHECK_GE(padded_h, kernel_h) << op_name << ": padded height (" << padded_h
                               << ") < kernel_h (" << kernel_h << ")";
  CHECK_GE(padded_w, kernel_w) << op_name << ": padded width (" << padded_w
                               << ") < kernel_w (" << kernel_w << ")";

  const int64_t out_h = (padded_h - kernel_h) / stride_h + 1;
  const int64_t out_w = (padded_w - kernel_w) / stride_w + 1;
  CHECK_GT(out_h, 0) << op_name << ": computed out_h must be > 0";
  CHECK_GT(out_w, 0) << op_name << ": computed out_w must be > 0";
  return {out_h, out_w};
}

Conv2dShape ValidateConv2dInputs(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &weight,
                                 const std::shared_ptr<Tensor> &bias,
                                 int64_t stride_h, int64_t stride_w,
                                 int64_t padding_h, int64_t padding_w,
                                 int64_t groups, std::string_view op_name) {
  const NCHWShape in_shape = ValidateNCHWInput(input, op_name);
  CHECK(weight != nullptr) << op_name << ": weight tensor must not be null";
  CHECK(input->GetDevice() == weight->GetDevice())
      << op_name << ": input and weight must reside on the same device";
  CHECK_EQ(static_cast<int>(input->Dtype()), static_cast<int>(weight->Dtype()))
      << op_name << ": input and weight dtype mismatch";

  const auto &w_dims = weight->Dims();
  CHECK_EQ(w_dims.size(), 4U)
      << op_name << ": expected 4D weight [C_out, C_in/groups, kH, kW], got "
      << w_dims.size() << "D";
  CHECK_GT(groups, 0) << op_name << ": groups must be > 0";

  const int64_t out_channels = w_dims[0];
  const int64_t in_channels_per_group = w_dims[1];
  const int64_t kernel_h = w_dims[2];
  const int64_t kernel_w = w_dims[3];

  CHECK_GT(out_channels, 0) << op_name << ": out_channels must be > 0";
  CHECK_EQ(in_shape.c % groups, 0)
      << op_name << ": in_channels (" << in_shape.c
      << ") must be divisible by groups (" << groups << ")";
  CHECK_EQ(out_channels % groups, 0)
      << op_name << ": out_channels (" << out_channels
      << ") must be divisible by groups (" << groups << ")";
  CHECK_EQ(in_channels_per_group, in_shape.c / groups)
      << op_name << ": weight dim[1] (" << in_channels_per_group
      << ") != in_channels / groups (" << in_shape.c / groups << ")";

  if (bias != nullptr) {
    CHECK(input->GetDevice() == bias->GetDevice())
        << op_name << ": input and bias must reside on the same device";
    CHECK_EQ(static_cast<int>(input->Dtype()), static_cast<int>(bias->Dtype()))
        << op_name << ": input and bias dtype mismatch";
    CHECK_EQ(bias->Dims().size(), 1U) << op_name << ": bias must be 1D [C_out]";
    CHECK_EQ(bias->Dims()[0], out_channels)
        << op_name << ": bias length (" << bias->Dims()[0]
        << ") != out_channels (" << out_channels << ")";
  }

  const auto [out_h, out_w] =
      ComputeConv2dOutputHW(in_shape.h, in_shape.w, kernel_h, kernel_w,
                            stride_h, stride_w, padding_h, padding_w, op_name);

  return Conv2dShape{
      .input = in_shape,
      .out_channels = out_channels,
      .kernel_h = kernel_h,
      .kernel_w = kernel_w,
      .out_h = out_h,
      .out_w = out_w,
      .in_channels_per_group = in_channels_per_group,
      .out_channels_per_group = out_channels / groups,
  };
}

std::pair<int64_t, int64_t> ComputePool2dOutputHW(
    int64_t in_h, int64_t in_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    std::string_view op_name) {
  CHECK_GT(kernel_h, 0) << op_name << ": kernel_h must be > 0";
  CHECK_GT(kernel_w, 0) << op_name << ": kernel_w must be > 0";
  CHECK_GT(stride_h, 0) << op_name << ": stride_h must be > 0";
  CHECK_GT(stride_w, 0) << op_name << ": stride_w must be > 0";
  CHECK_GE(padding_h, 0) << op_name << ": padding_h must be >= 0";
  CHECK_GE(padding_w, 0) << op_name << ": padding_w must be >= 0";
  CHECK_LE(padding_h * 2, kernel_h)
      << op_name
      << ": pad should be at most half of kernel size (padding_h=" << padding_h
      << ", kernel_h=" << kernel_h << ")";
  CHECK_LE(padding_w * 2, kernel_w)
      << op_name
      << ": pad should be at most half of kernel size (padding_w=" << padding_w
      << ", kernel_w=" << kernel_w << ")";

  return ComputeConv2dOutputHW(in_h, in_w, kernel_h, kernel_w, stride_h,
                               stride_w, padding_h, padding_w, op_name);
}

void ValidateAdaptivePool2dOutputSize(int64_t out_h, int64_t out_w,
                                      std::string_view op_name) {
  CHECK_GT(out_h, 0) << op_name << ": output_h must be > 0, got " << out_h;
  CHECK_GT(out_w, 0) << op_name << ": output_w must be > 0, got " << out_w;
}

CudnnVisionMode ParseCudnnVisionMode(std::string_view value) {
  if (value.empty() || value == "1" || value == "true" || value == "TRUE" ||
      value == "on" || value == "ON" || value == "deterministic" ||
      value == "det") {
    return CudnnVisionMode::kDeterministic;
  }
  if (value == "0" || value == "false" || value == "FALSE" || value == "off" ||
      value == "OFF" || value == "native") {
    return CudnnVisionMode::kOff;
  }
  if (value == "fast" || value == "FAST" || value == "nondet" ||
      value == "nondeterministic") {
    return CudnnVisionMode::kFast;
  }
  LOG(WARNING) << "Unknown INFINI_CUDNN_VISION='" << value
               << "', defaulting to deterministic";
  return CudnnVisionMode::kDeterministic;
}

CudnnVisionMode GetCudnnVisionMode() {
  static const CudnnVisionMode mode = []() {
    const char *env = std::getenv("INFINI_CUDNN_VISION");
    return ParseCudnnVisionMode(env != nullptr ? std::string_view(env)
                                               : std::string_view{});
  }();
  return mode;
}

}  // namespace infini_train::nn::vision
