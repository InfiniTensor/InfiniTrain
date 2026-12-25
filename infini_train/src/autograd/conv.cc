#include "infini_train/include/autograd/conv.h"

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
// -1 indicates no programmatic override has been set via SetConvBackend().
std::atomic<int8_t> g_conv_backend_override{-1};

ConvBackend ParseConvBackendEnv() {
  const char *env = std::getenv("INFINITRAIN_CONV_BACKEND");
  if (env == nullptr || env[0] == '\0') {
    env = std::getenv("INFINI_CONV_BACKEND");
  }
  if (env == nullptr || env[0] == '\0') {
    return ConvBackend::kAuto;
  }
  std::string val(env);
  for (char &ch : val) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (val == "auto") {
    return ConvBackend::kAuto;
  }
  if (val == "custom" || val == "custom_gemm") {
    return ConvBackend::kCustom;
  }
  if (val == "cudnn") {
    return ConvBackend::kCudnn;
  }
  if (val == "im2col" || val == "im2col_gemm") {
    return ConvBackend::kIm2ColGemm;
  }
  LOG(WARNING) << "Unknown conv backend env='" << env
               << "', falling back to ConvBackend::kAuto.";
  return ConvBackend::kAuto;
}
}  // namespace

ConvBackend GetConvBackend() {
  const int8_t override_val =
      g_conv_backend_override.load(std::memory_order_relaxed);
  if (override_val >= 0) {
    return static_cast<ConvBackend>(override_val);
  }
  return ParseConvBackendEnv();
}

void SetConvBackend(ConvBackend backend) {
  g_conv_backend_override.store(static_cast<int8_t>(backend),
                                std::memory_order_relaxed);
}

void ClearConvBackendOverride() {
  g_conv_backend_override.store(-1, std::memory_order_relaxed);
}

bool HasConvBackendOverride() {
  return g_conv_backend_override.load(std::memory_order_relaxed) >= 0;
}

bool IsCudnnAvailable() {
  return Dispatcher::Instance().HasKernel(
      {Device::DeviceType::kCUDA, "Conv2dCudnnAvailable"});
}
}  // namespace infini_train

namespace infini_train::autograd {

void SetConv2dCudaBackend(Conv2dCudaBackend backend) {
  switch (backend) {
    case Conv2dCudaBackend::kAuto:
      SetConvBackend(ConvBackend::kAuto);
      break;
    case Conv2dCudaBackend::kCudnn:
      SetConvBackend(ConvBackend::kCudnn);
      break;
    case Conv2dCudaBackend::kCustomGemm:
      SetConvBackend(ConvBackend::kCustom);
      break;
    case Conv2dCudaBackend::kIm2ColGemm:
      SetConvBackend(ConvBackend::kIm2ColGemm);
      break;
  }
}

Conv2dCudaBackend GetConv2dCudaBackend() {
  switch (GetConvBackend()) {
    case ConvBackend::kAuto:
      return Conv2dCudaBackend::kAuto;
    case ConvBackend::kCudnn:
      return Conv2dCudaBackend::kCudnn;
    case ConvBackend::kCustom:
      return Conv2dCudaBackend::kCustomGemm;
    case ConvBackend::kIm2ColGemm:
      return Conv2dCudaBackend::kIm2ColGemm;
  }
  return Conv2dCudaBackend::kAuto;
}

Conv2d::Conv2d(Conv2dParams params) : Function(kType), params_(params) {
  CHECK_GT(params_.stride_h, 0);
  CHECK_GT(params_.stride_w, 0);
  CHECK_GE(params_.pad_h, 0);
  CHECK_GE(params_.pad_w, 0);
  CHECK_GT(params_.dilation_h, 0);
  CHECK_GT(params_.dilation_w, 0);
  CHECK_GT(params_.groups, 0);
}

Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups)
    : Conv2d(Conv2dParams{
          .stride_h = stride.first,
          .stride_w = stride.second,
          .pad_h = padding.first,
          .pad_w = padding.second,
          .dilation_h = dilation.first,
          .dilation_w = dilation.second,
          .groups = groups,
      }) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  CHECK_NE(input_tensors[0], nullptr);
  CHECK_NE(input_tensors[1], nullptr);

  auto input = input_tensors[0]->IsContiguous()
                   ? input_tensors[0]
                   : input_tensors[0]->Contiguous();
  auto weight = input_tensors[1]->IsContiguous()
                    ? input_tensors[1]
                    : input_tensors[1]->Contiguous();
  std::shared_ptr<Tensor> bias = nullptr;
  if (input_tensors.size() == 3 && input_tensors[2] != nullptr) {
    bias = input_tensors[2]->IsContiguous() ? input_tensors[2]
                                            : input_tensors[2]->Contiguous();
  }

  const auto device = input->GetDevice().type();
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, params_);
  return {output};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  input_arity_ = input_tensors.size();
  has_bias_ = (input_tensors.size() == 3 && input_tensors[2] != nullptr);
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();

  const auto &needs = ctx_.needs_input_grad();
  const bool need_input_grad = needs.empty() || needs[0];
  const bool need_weight_grad = needs.size() <= 1 || needs[1];

  auto saved_input = need_weight_grad
                         ? (input->IsContiguous() ? input : input->Contiguous())
                         : nullptr;
  auto saved_weight =
      need_input_grad ? (weight->IsContiguous() ? weight : weight->Contiguous())
                      : nullptr;
  ctx_.SaveForBackward({saved_input, saved_weight});
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  CHECK_GE(grad_outputs.size(), 1);
  CHECK_NE(grad_outputs[0], nullptr);
  auto grad_output = grad_outputs[0]->IsContiguous()
                         ? grad_outputs[0]
                         : grad_outputs[0]->Contiguous();

  const auto &needs = ctx_.needs_input_grad();
  const bool need_input_grad = needs.empty() || needs[0];
  const bool need_weight_grad = needs.size() <= 1 || needs[1];
  const bool need_bias_grad = has_bias_ && (needs.size() <= 2 || needs[2]);

  const auto device = grad_output->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "Conv2dBackward"}, input, weight, grad_output,
              input_dims_, weight_dims_, params_,
              static_cast<bool>(need_input_grad),
              static_cast<bool>(need_weight_grad),
              static_cast<bool>(need_bias_grad));

  if (input_arity_ == 3) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
