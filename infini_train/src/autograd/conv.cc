#include "infini_train/include/autograd/conv.h"

#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

Conv2d::Conv2d(int64_t stride_h, int64_t stride_w, int64_t padding_h,
               int64_t padding_w, int64_t groups)
    : Function(kType),
      stride_h_(stride_h),
      stride_w_(stride_w),
      padding_h_(padding_h),
      padding_w_(padding_w),
      groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2U || input_tensors.size() == 3U)
      << "Conv2d expects 2 (no bias) or 3 (with bias) input tensors";
  auto input = nn::vision::EnsureContiguous(input_tensors[0]);
  auto weight = nn::vision::EnsureContiguous(input_tensors[1]);
  std::shared_ptr<Tensor> bias =
      input_tensors.size() == 3U
          ? nn::vision::EnsureContiguous(input_tensors[2])
          : nullptr;

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_h_, stride_w_,
      padding_h_, padding_w_, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const bool need_input =
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1U && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});
  bias_ = input_tensors.size() == 3U;
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2U);
  CHECK_EQ(grad_outputs.size(), 1U);

  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  auto grad_output = nn::vision::EnsureContiguous(grad_outputs[0]);

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Conv2d::Backward";
  const bool need_grad_input = ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1U && ctx_.needs_input_grad()[1];
  const bool need_grad_bias = bias_ && ctx_.needs_input_grad().size() > 2U &&
                              ctx_.needs_input_grad()[2];

  auto device = grad_output->GetDevice().type();
  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  if (need_grad_input && need_grad_weight) {
    auto input_contig = nn::vision::EnsureContiguous(input);
    auto weight_contig = nn::vision::EnsureContiguous(weight);
    auto [dx, dw] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "Conv2dBackwardInputWeight"}, input_contig,
                weight_contig, grad_output, stride_h_, stride_w_, padding_h_,
                padding_w_, groups_);
    grad_input = std::move(dx);
    grad_weight = std::move(dw);
  } else if (need_grad_input) {
    auto weight_contig = nn::vision::EnsureContiguous(weight);
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, weight_contig, grad_output,
        input_dims_, stride_h_, stride_w_, padding_h_, padding_w_, groups_);
  } else if (need_grad_weight) {
    auto input_contig = nn::vision::EnsureContiguous(input);
    grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardWeight"}, input_contig, grad_output,
        weight_dims_, stride_h_, stride_w_, padding_h_, padding_w_, groups_);
  }
  if (need_grad_bias) {
    grad_bias = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardBias"}, grad_output);
  }

  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
