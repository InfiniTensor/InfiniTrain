#include "infini_train/include/autograd/conv.h"

#include <atomic>
#include <cstdlib>
#include <ostream>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

namespace {
std::atomic<int> &ConvBackendStorage() {
  static std::atomic<int> backend = []() {
    if (const char *env = std::getenv("INFINI_CONV_BACKEND");
        env != nullptr && env[0] != '\0') {
      return static_cast<int>(ParseConv2dBackend(env));
    }
    return static_cast<int>(Conv2dBackend::kAuto);
  }();
  return backend;
}
}  // namespace

Conv2dBackend GetDefaultConv2dBackend() {
  return static_cast<Conv2dBackend>(
      ConvBackendStorage().load(std::memory_order_relaxed));
}

void SetDefaultConv2dBackend(Conv2dBackend backend) {
  ConvBackendStorage().store(static_cast<int>(backend),
                             std::memory_order_relaxed);
}

Conv2dBackend ParseConv2dBackend(std::string_view name) {
  if (name == "auto") {
    return Conv2dBackend::kAuto;
  }
  if (name == "cudnn") {
    return Conv2dBackend::kCudnn;
  }
  if (name == "im2col") {
    return Conv2dBackend::kIm2Col;
  }
  if (name == "naive") {
    return Conv2dBackend::kNaive;
  }
  LOG(FATAL) << "Unsupported Conv2d backend: " << name
             << " (expected auto|cudnn|im2col|naive)";
  return Conv2dBackend::kAuto;
}

Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups) {
  CHECK_EQ(dilation_.first, 1) << "Conv2d MVP only supports dilation == 1";
  CHECK_EQ(dilation_.second, 1) << "Conv2d MVP only supports dilation == 1";
  CHECK_GT(groups_, 0) << "Conv2d groups must be > 0";
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2U || input_tensors.size() == 3U);
  auto input = nn::EnsureContiguous(input_tensors[0]);
  auto weight = nn::EnsureContiguous(input_tensors[1]);
  std::shared_ptr<Tensor> bias = input_tensors.size() == 3U
                                     ? nn::EnsureContiguous(input_tensors[2])
                                     : nullptr;

  const auto in_shape = nn::ValidateNCHW(input, "Conv2d");
  const auto &w_dims = weight->Dims();
  CHECK_EQ(w_dims.size(), 4U)
      << "Conv2d weight must be 4D [C_out, C_in/g, kH, kW]";
  CHECK_EQ(in_shape.c % groups_, 0)
      << "Conv2d in_channels must be divisible by groups";
  CHECK_EQ(w_dims[0] % groups_, 0)
      << "Conv2d out_channels must be divisible by groups";
  CHECK_EQ(w_dims[1], in_shape.c / groups_)
      << "Conv2d weight dim[1] mismatch with in_channels / groups";
  if (bias != nullptr) {
    CHECK_EQ(bias->Dims().size(), 1U);
    CHECK_EQ(bias->Dims()[0], w_dims[0]);
  }

  auto weight_compute = weight;
  saved_weight_cast_.reset();
  if (weight->Dtype() != input->Dtype()) {
    weight_compute = std::make_shared<Tensor>(weight->To(input->Dtype()));
    if (!ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0]) {
      saved_weight_cast_ = weight_compute;
    }
  }

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight_compute, bias, stride_.first,
      stride_.second, padding_.first, padding_.second, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  auto input = nn::EnsureContiguous(input_tensors[0]);
  auto weight = nn::EnsureContiguous(input_tensors[1]);
  const bool need_input =
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1U && ctx_.needs_input_grad()[1];

  auto weight_for_bwd =
      need_input ? (saved_weight_cast_ ? saved_weight_cast_ : weight) : nullptr;
  saved_weight_cast_.reset();
  ctx_.SaveForBackward({need_weight ? input : nullptr, weight_for_bwd});
  has_bias_ = (input_tensors.size() == 3U);
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();
  weight_dtype_ = weight->Dtype();
  bias_dtype_ = has_bias_ ? input_tensors[2]->Dtype() : DataType::kFLOAT32;
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2U);
  CHECK_EQ(grad_outputs.size(), 1U);

  const auto &input = saved[0];
  const auto &weight = saved[1];
  auto grad_output = nn::EnsureContiguous(grad_outputs[0]);
  auto device = grad_output->GetDevice().type();

  const bool need_grad_input =
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1U && ctx_.needs_input_grad()[1];
  const bool need_grad_bias = has_bias_ &&
                              ctx_.needs_input_grad().size() > 2U &&
                              ctx_.needs_input_grad()[2];

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  if (need_grad_input) {
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, grad_output, weight, input_dims_,
        stride_.first, stride_.second, padding_.first, padding_.second,
        groups_);
  }
  if (need_grad_weight) {
    grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardWeight"}, grad_output, input, weight_dims_,
        stride_.first, stride_.second, padding_.first, padding_.second,
        groups_);
    if (grad_weight->Dtype() != weight_dtype_) {
      grad_weight = std::make_shared<Tensor>(grad_weight->To(weight_dtype_));
    }
  }
  if (need_grad_bias) {
    grad_bias = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardBias"}, grad_output);
    if (grad_bias->Dtype() != bias_dtype_) {
      grad_bias = std::make_shared<Tensor>(grad_bias->To(bias_dtype_));
    }
  }

  if (has_bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
