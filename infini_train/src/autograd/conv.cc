#include "infini_train/include/autograd/conv.h"

#include <ostream>
#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision_utils.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups,
               std::shared_ptr<Tensor> bn_running_mean,
               std::shared_ptr<Tensor> bn_running_var,
               std::shared_ptr<Tensor> bn_num_batches_tracked,
               float bn_momentum, float bn_eps, bool fuse_bn_stats)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups),
      bn_running_mean_(std::move(bn_running_mean)),
      bn_running_var_(std::move(bn_running_var)),
      bn_num_batches_tracked_(std::move(bn_num_batches_tracked)),
      bn_momentum_(bn_momentum),
      bn_eps_(bn_eps),
      fuse_bn_stats_(fuse_bn_stats) {}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2d::TakeFusedBnStats() {
  return {std::move(fused_save_mean_), std::move(fused_save_invstd_)};
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto input = EnsureContiguousNCHW(input_tensors[0], "Conv2d");
  const auto weight = EnsureContiguousNCHW(input_tensors[1], "Conv2d::weight");
  const std::shared_ptr<Tensor> bias =
      input_tensors.size() == 3 ? input_tensors[2] : nullptr;

  auto device = input->GetDevice().type();
  cached_winograd_v_.reset();
  const bool is_wino_cache = stride_.first == 1 && stride_.second == 1 &&
                             padding_.first == 1 && padding_.second == 1 &&
                             dilation_.first == 1 && dilation_.second == 1 &&
                             groups_ == 1 && weight->Dims().size() == 4 &&
                             weight->Dims()[2] == 3 && weight->Dims()[3] == 3;
  const bool is_s2_cache = stride_.first == 2 && stride_.second == 2 &&
                           dilation_.first == 1 && dilation_.second == 1 &&
                           groups_ == 1 && weight->Dims().size() == 4 &&
                           ((weight->Dims()[2] == 3 && weight->Dims()[3] == 3 &&
                             padding_.first == 1 && padding_.second == 1) ||
                            (weight->Dims()[2] == 1 && weight->Dims()[3] == 1 &&
                             padding_.first == 0 && padding_.second == 0));
  const bool is_pw1x1_cache = stride_.first == 1 && stride_.second == 1 &&
                              padding_.first == 0 && padding_.second == 0 &&
                              dilation_.first == 1 && dilation_.second == 1 &&
                              groups_ == 1 && weight->Dims().size() == 4 &&
                              weight->Dims()[2] == 1 && weight->Dims()[3] == 1;
  const bool want_cache =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1] &&
      (is_wino_cache || is_s2_cache || is_pw1x1_cache) &&
      Dispatcher::Instance().HasKernel({device, "Conv2dForwardWithCache"});
  fused_save_mean_.reset();
  fused_save_invstd_.reset();
  if (fuse_bn_stats_ &&
      Dispatcher::Instance().HasKernel({device, "Conv2dForwardWithBnStats"})) {
    auto [output, cached_v, save_mean, save_invstd] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "Conv2dForwardWithBnStats"}, input, weight, bias,
                stride_.first, stride_.second, padding_.first, padding_.second,
                dilation_.first, dilation_.second, groups_, bn_running_mean_,
                bn_running_var_, bn_num_batches_tracked_, bn_momentum_, bn_eps_,
                want_cache);
    cached_winograd_v_ = std::move(cached_v);
    fused_save_mean_ = std::move(save_mean);
    fused_save_invstd_ = std::move(save_invstd);
    return {output};
  }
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

bool Conv2d::SupportsInPlaceGradInputAccum() const { return true; }

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, nullptr);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::BackwardWithAccum(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    const std::shared_ptr<Tensor> &accum_grad_input0) {
  return BackwardImpl(grad_outputs, accum_grad_input0);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    const std::shared_ptr<Tensor> &accum_grad_input0) {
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
  const bool can_dual_cached_v =
      need_grad_input && need_grad_weight && cached_v != nullptr &&
      Dispatcher::Instance().HasKernel(
          {device, "Conv2dBackwardInputAndWeightCachedV"});
  const bool can_dual_flat = !can_dual_cached_v && need_grad_input &&
                             need_grad_weight && cached_v == nullptr &&
                             input != nullptr && weight != nullptr &&
                             groups_ == 1 &&
                             Dispatcher::Instance().HasKernel(
                                 {device, "Conv2dBackwardInputAndWeightFlat"});
  if (can_dual_cached_v) {
    const std::shared_ptr<Tensor> accum_arg =
        (accum_grad_input0 != nullptr &&
         accum_grad_input0->Dtype() == grad_output->Dtype() &&
         accum_grad_input0->Dims() == input_dims_)
            ? accum_grad_input0
            : nullptr;
    auto [gi, gw] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "Conv2dBackwardInputAndWeightCachedV"}, weight,
                cached_v, grad_output, accum_arg, input_dims_, weight_dims_,
                stride_.first, stride_.second, padding_.first, padding_.second,
                dilation_.first, dilation_.second, groups_);
    grad_input = std::move(gi);
    grad_weight = std::move(gw);
  } else if (can_dual_flat) {
    const std::shared_ptr<Tensor> accum_arg =
        (accum_grad_input0 != nullptr &&
         accum_grad_input0->Dtype() == grad_output->Dtype() &&
         accum_grad_input0->Dims() == input_dims_)
            ? accum_grad_input0
            : nullptr;
    auto [gi, gw] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "Conv2dBackwardInputAndWeightFlat"}, input, weight,
                grad_output, accum_arg, input_dims_, weight_dims_,
                stride_.first, stride_.second, padding_.first, padding_.second,
                dilation_.first, dilation_.second, groups_);
    grad_input = std::move(gi);
    grad_weight = std::move(gw);
  } else {
    if (need_grad_input) {
      const bool can_accum =
          accum_grad_input0 != nullptr &&
          accum_grad_input0->Dtype() == grad_output->Dtype() &&
          accum_grad_input0->Dims() == input_dims_ &&
          Dispatcher::Instance().HasKernel(
              {device, "Conv2dBackwardInputAccum"});
      if (can_accum) {
        grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "Conv2dBackwardInputAccum"}, weight, grad_output,
            accum_grad_input0, input_dims_, stride_.first, stride_.second,
            padding_.first, padding_.second, dilation_.first, dilation_.second,
            groups_);
      } else {
        grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "Conv2dBackwardInput"}, weight, grad_output, input_dims_,
            stride_.first, stride_.second, padding_.first, padding_.second,
            dilation_.first, dilation_.second, groups_);
      }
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
