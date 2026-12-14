#include "infini_train/include/autograd/conv.h"

#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision_utils.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto input = EnsureContiguousNCHW(input_tensors[0], "Conv2d");
  const auto weight = EnsureContiguousNCHW(input_tensors[1], "Conv2d::weight");
  const std::shared_ptr<Tensor> bias =
      input_tensors.size() == 3 ? input_tensors[2] : nullptr;

  auto device = input->GetDevice().type();
  cached_winograd_v_.reset();
  const bool want_cache =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1] &&
      stride_.first == 1 && stride_.second == 1 && padding_.first == 1 &&
      padding_.second == 1 && dilation_.first == 1 && dilation_.second == 1 &&
      groups_ == 1 && weight->Dims().size() == 4 && weight->Dims()[2] == 3 &&
      weight->Dims()[3] == 3 &&
      Dispatcher::Instance().HasKernel({device, "Conv2dForwardWithCache"});
  if (want_cache) {
    auto [output, cached_v] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "Conv2dForwardWithCache"}, input, weight, bias,
                stride_.first, stride_.second, padding_.first, padding_.second,
                dilation_.first, dilation_.second, groups_);
    cached_winograd_v_ = std::move(cached_v);
    return {output};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_.first,
      stride_.second, padding_.first, padding_.second, dilation_.first,
      dilation_.second, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const bool need_input =
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  if (need_weight && cached_winograd_v_ != nullptr) {
    ctx_.SaveForBackward(
        {nullptr, need_input ? weight : nullptr, cached_winograd_v_});
  } else {
    ctx_.SaveForBackward(
        {need_weight ? input : nullptr, need_input ? weight : nullptr});
  }
  cached_winograd_v_.reset();
  bias_ = input_tensors.size() == 3;
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK(saved_tensors.size() == 2 || saved_tensors.size() == 3);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const std::shared_ptr<Tensor> cached_v =
      saved_tensors.size() == 3 ? saved_tensors[2] : nullptr;
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "Conv2dBackward");

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Conv2d::Backward";
  const bool need_grad_input = ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  const bool need_grad_bias =
      bias_ && ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  auto device = grad_output->GetDevice().type();
  if (need_grad_input) {
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, weight, grad_output, input_dims_,
        stride_.first, stride_.second, padding_.first, padding_.second,
        dilation_.first, dilation_.second, groups_);
  }
  if (need_grad_weight) {
    if (cached_v != nullptr) {
      grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "Conv2dBackwardWeightCachedV"}, cached_v, grad_output,
          input_dims_, weight_dims_, stride_.first, stride_.second,
          padding_.first, padding_.second, dilation_.first, dilation_.second,
          groups_);
    } else {
      grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "Conv2dBackwardWeight"}, input, grad_output, weight_dims_,
          stride_.first, stride_.second, padding_.first, padding_.second,
          dilation_.first, dilation_.second, groups_);
    }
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
