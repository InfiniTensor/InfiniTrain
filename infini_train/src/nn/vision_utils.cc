#include "infini_train/include/nn/vision_utils.h"

#include <array>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {

void Check1DChannelTensor(const std::shared_ptr<Tensor> &tensor,
                          int64_t expected_channels, const Device &device,
                          const char *op_name, const char *tensor_name) {
  CHECK_EQ(tensor->Dims().size(), 1u)
      << op_name << ": " << tensor_name << " must be 1D, got "
      << tensor->Dims().size() << "D";
  CHECK_EQ(tensor->Dims()[0], expected_channels)
      << op_name << ": " << tensor_name << " size mismatch (expected "
      << expected_channels << ", got " << tensor->Dims()[0] << ")";
  CHECK(tensor->GetDevice() == device)
      << op_name << ": " << tensor_name
      << " must be on the same device as input";
}

}  // namespace

void CheckPositive4DDims(const std::vector<int64_t> &dims, const char *op_name,
                         const char *tensor_name) {
  CHECK_EQ(dims.size(), 4u) << op_name << ": " << tensor_name
                            << " must be 4D (NCHW), got " << dims.size() << "D";
  for (int i = 0; i < 4; ++i) {
    CHECK_GT(dims[i], 0) << op_name << ": " << tensor_name << " dim[" << i
                         << "] must be positive, got " << dims[i];
  }
}

std::shared_ptr<Tensor> EnsureContiguous4D(
    const std::shared_ptr<Tensor> &tensor, const char *op_name) {
  CHECK(tensor != nullptr) << op_name << ": input tensor must not be null";
  CheckPositive4DDims(tensor->Dims(), op_name, "input");
  // Tensor::IsContiguous() is currently a placeholder returning true; avoid
  // inserting redundant NoOp nodes when already contiguous.
  return tensor->IsContiguous() ? tensor : tensor->Contiguous();
}

std::vector<int64_t> ValidateAndComputeConv2dOutputShape(
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &bias, const std::array<int64_t, 2> &stride,
    const std::array<int64_t, 2> &padding,
    const std::array<int64_t, 2> &dilation, int64_t groups) {
  constexpr const char *kOpName = "Conv2d";
  CheckPositive4DDims(input_dims, kOpName, "input");
  CheckPositive4DDims(weight_dims, kOpName, "weight");

  const int64_t n = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];

  const int64_t c_out = weight_dims[0];
  const int64_t c_in_per_group = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];

  CHECK_GT(groups, 0) << "Conv2d: groups must be positive, got " << groups;
  CHECK_EQ(c_in % groups, 0)
      << "Conv2d: in_channels (" << c_in << ") must be divisible by groups ("
      << groups << ")";
  CHECK_EQ(c_out % groups, 0)
      << "Conv2d: out_channels (" << c_out << ") must be divisible by groups ("
      << groups << ")";
  CHECK_EQ(c_in_per_group, c_in / groups)
      << "Conv2d: weight dim[1] (" << c_in_per_group
      << ") must equal in_channels / groups (" << (c_in / groups) << ")";

  CHECK_GT(stride[0], 0) << "Conv2d: stride_h must be positive";
  CHECK_GT(stride[1], 0) << "Conv2d: stride_w must be positive";
  CHECK_GE(padding[0], 0) << "Conv2d: padding_h must be non-negative";
  CHECK_GE(padding[1], 0) << "Conv2d: padding_w must be non-negative";
  CHECK_EQ(dilation[0], 1) << "Conv2d: only dilation == 1 is supported";
  CHECK_EQ(dilation[1], 1) << "Conv2d: only dilation == 1 is supported";

  if (bias != nullptr) {
    CHECK_EQ(bias->Dims().size(), 1u) << "Conv2d: bias must be 1D";
    CHECK_EQ(bias->Dims()[0], c_out)
        << "Conv2d: bias size (" << bias->Dims()[0]
        << ") must match out_channels (" << c_out << ")";
  }

  const int64_t h_padded = h_in + 2 * padding[0];
  const int64_t w_padded = w_in + 2 * padding[1];
  CHECK_GE(h_padded, k_h) << "Conv2d: padded height (" << h_padded
                          << ") is smaller than kernel height (" << k_h << ")";
  CHECK_GE(w_padded, k_w) << "Conv2d: padded width (" << w_padded
                          << ") is smaller than kernel width (" << k_w << ")";

  const int64_t h_out = (h_padded - k_h) / stride[0] + 1;
  const int64_t w_out = (w_padded - k_w) / stride[1] + 1;
  CHECK_GT(h_out, 0);
  CHECK_GT(w_out, 0);
  return {n, c_out, h_out, w_out};
}

void ValidatePool2dParams(const std::array<int64_t, 2> &kernel_size,
                          const std::array<int64_t, 2> &stride,
                          const std::array<int64_t, 2> &padding) {
  CHECK_GT(kernel_size[0], 0) << "Pool2d: kernel_h must be positive";
  CHECK_GT(kernel_size[1], 0) << "Pool2d: kernel_w must be positive";
  CHECK_GT(stride[0], 0) << "Pool2d: stride_h must be positive";
  CHECK_GT(stride[1], 0) << "Pool2d: stride_w must be positive";
  CHECK_GE(padding[0], 0) << "Pool2d: padding_h must be non-negative";
  CHECK_GE(padding[1], 0) << "Pool2d: padding_w must be non-negative";
  CHECK_LE(padding[0], kernel_size[0] / 2)
      << "Pool2d: padding_h (" << padding[0]
      << ") must be at most kernel_h / 2 (" << (kernel_size[0] / 2) << ")";
  CHECK_LE(padding[1], kernel_size[1] / 2)
      << "Pool2d: padding_w (" << padding[1]
      << ") must be at most kernel_w / 2 (" << (kernel_size[1] / 2) << ")";
}

std::vector<int64_t> ValidateAndComputePool2dOutputShape(
    const std::vector<int64_t> &input_dims,
    const std::array<int64_t, 2> &kernel_size,
    const std::array<int64_t, 2> &stride,
    const std::array<int64_t, 2> &padding) {
  constexpr const char *kOpName = "Pool2d";
  CheckPositive4DDims(input_dims, kOpName, "input");
  ValidatePool2dParams(kernel_size, stride, padding);

  const int64_t h_padded = input_dims[2] + 2 * padding[0];
  const int64_t w_padded = input_dims[3] + 2 * padding[1];
  CHECK_GE(h_padded, kernel_size[0])
      << "Pool2d: padded height (" << h_padded
      << ") is smaller than kernel height (" << kernel_size[0] << ")";
  CHECK_GE(w_padded, kernel_size[1])
      << "Pool2d: padded width (" << w_padded
      << ") is smaller than kernel width (" << kernel_size[1] << ")";

  const int64_t h_out = (h_padded - kernel_size[0]) / stride[0] + 1;
  const int64_t w_out = (w_padded - kernel_size[1]) / stride[1] + 1;
  CHECK_GT(h_out, 0);
  CHECK_GT(w_out, 0);
  return {input_dims[0], input_dims[1], h_out, w_out};
}

void ValidateBatchNorm2dArgs(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var, bool training, float eps,
    int64_t num_features, const std::shared_ptr<Tensor> &num_batches_tracked) {
  constexpr const char *kOpName = "BatchNorm2d";
  CHECK(input != nullptr) << "BatchNorm2d: input must not be null";
  CheckPositive4DDims(input->Dims(), kOpName, "input");
  CHECK(IsFloatingPointDType(input->Dtype()))
      << "BatchNorm2d: input must be a floating-point tensor";
  CHECK_GT(eps, 0.0f) << "BatchNorm2d: eps must be positive, got " << eps;

  if (training) {
    const int64_t m = input->Dims()[0] * input->Dims()[2] * input->Dims()[3];
    CHECK_GT(m, 1) << "BatchNorm2d: Expected more than 1 value per channel "
                      "when training, got N*H*W="
                   << m;
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr)
        << "BatchNorm2d: eval mode requires running_mean and running_var";
  }

  const int64_t channels = input->Dims()[1];
  if (num_features > 0) {
    CHECK_EQ(channels, num_features)
        << "BatchNorm2d: input channels (" << channels
        << ") must match num_features (" << num_features << ")";
  }

  const Device device = input->GetDevice();
  CHECK_EQ(weight != nullptr, bias != nullptr)
      << "BatchNorm2d: weight and bias must either both be provided or both be "
         "null";
  if (weight != nullptr) {
    Check1DChannelTensor(weight, channels, device, kOpName, "weight");
    CHECK(weight->Dtype() == DataType::kFLOAT32 ||
          weight->Dtype() == input->Dtype())
        << "BatchNorm2d: weight dtype must be FP32 or match input dtype";
  }
  if (bias != nullptr) {
    Check1DChannelTensor(bias, channels, device, kOpName, "bias");
    CHECK(bias->Dtype() == DataType::kFLOAT32 ||
          bias->Dtype() == input->Dtype())
        << "BatchNorm2d: bias dtype must be FP32 or match input dtype";
    if (weight != nullptr) {
      CHECK(bias->Dtype() == weight->Dtype())
          << "BatchNorm2d: weight and bias dtypes must match";
    }
  }

  CHECK_EQ(running_mean != nullptr, running_var != nullptr)
      << "BatchNorm2d: running_mean and running_var must either both be "
         "provided or both be null";
  if (running_mean != nullptr) {
    Check1DChannelTensor(running_mean, channels, device, kOpName,
                         "running_mean");
    Check1DChannelTensor(running_var, channels, device, kOpName, "running_var");
    CHECK(running_mean->Dtype() == running_var->Dtype())
        << "BatchNorm2d: running_mean and running_var dtypes must match";
    CHECK(running_mean->Dtype() == DataType::kFLOAT32 ||
          running_mean->Dtype() == input->Dtype())
        << "BatchNorm2d: running stats must be FP32 or match input dtype";
  }
  if (num_batches_tracked != nullptr) {
    CHECK(num_batches_tracked->GetDevice() == device)
        << "BatchNorm2d: num_batches_tracked must be on the same device as "
           "input";
    CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
        << "BatchNorm2d: num_batches_tracked must have kINT64 dtype";
    CHECK_EQ(num_batches_tracked->NumElements(), 1u)
        << "BatchNorm2d: num_batches_tracked must be a 1-element scalar tensor";
  }
}

}  // namespace infini_train::nn
