#include "infini_train/include/autograd/normalization.h"

#include <cstddef>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/vision_utils.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];

  auto device = input->GetDevice().type();
  auto [output, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormForward"}, input, weight, bias, eps_);
  return {output, mean, rstd};
}

void LayerNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &mean = output_tensors[1];
  const auto &rstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({mean, rstd});
  ctx_.SaveForBackward({input, weight, bias, mean, rstd});
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 5);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &mean = saved_tensors[3];
  const auto &rstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"}, input, weight, bias, mean, rstd,
              grad_output);
  return {grad_input, grad_weight, grad_bias};
}

BatchNorm2d::BatchNorm2d(bool training, float momentum, float eps,
                         std::shared_ptr<Tensor> running_mean,
                         std::shared_ptr<Tensor> running_var,
                         std::shared_ptr<Tensor> num_batches_tracked,
                         int32_t act_type, bool has_add,
                         std::shared_ptr<Tensor> pre_mean,
                         std::shared_ptr<Tensor> pre_invstd)
    : Function(kType),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      pre_mean_(std::move(pre_mean)),
      pre_invstd_(std::move(pre_invstd)),
      act_type_(act_type),
      has_add_(has_add) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto input = EnsureContiguousNCHW(input_tensors[0], "BatchNorm2d");
  auto device = input->GetDevice().type();
  if (!has_add_) {
    CHECK(input_tensors.size() == 1 || input_tensors.size() == 3);
    const std::shared_ptr<Tensor> weight =
        input_tensors.size() == 3 ? input_tensors[1] : nullptr;
    const std::shared_ptr<Tensor> bias =
        input_tensors.size() == 3 ? input_tensors[2] : nullptr;
    const bool use_pre = pre_mean_ != nullptr && pre_invstd_ != nullptr &&
                         Dispatcher::Instance().HasKernel(
                             {device, "BatchNorm2dForwardWithPreStats"});
    auto [output, save_mean, save_invstd] =
        use_pre ? Dispatcher::Instance()
                      .Call<std::tuple<std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>>>(
                          {device, "BatchNorm2dForwardWithPreStats"}, input,
                          weight, bias, running_mean_, running_var_,
                          num_batches_tracked_, pre_mean_, pre_invstd_,
                          training_, momentum_, eps_, act_type_)
                : Dispatcher::Instance()
                      .Call<std::tuple<std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>>>(
                          {device, "BatchNorm2dForward"}, input, weight, bias,
                          running_mean_, running_var_, num_batches_tracked_,
                          training_, momentum_, eps_, act_type_);
    return {output, save_mean, save_invstd};
  }

  CHECK(input_tensors.size() == 2 || input_tensors.size() == 4);
  auto add_input = EnsureContiguousNCHW(input_tensors[1], "BatchNorm2dAdd");
  if (add_input->Dtype() != input->Dtype()) {
    add_input = std::make_shared<Tensor>(add_input->To(input->Dtype()));
  }
  const std::shared_ptr<Tensor> weight =
      input_tensors.size() == 4 ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bias =
      input_tensors.size() == 4 ? input_tensors[3] : nullptr;
  const bool use_pre = pre_mean_ != nullptr && pre_invstd_ != nullptr &&
                       Dispatcher::Instance().HasKernel(
                           {device, "BatchNorm2dAddForwardWithPreStats"});
  auto [output, save_mean, save_invstd] =
      use_pre
          ? Dispatcher::Instance()
                .Call<
                    std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                    {device, "BatchNorm2dAddForwardWithPreStats"}, input,
                    add_input, weight, bias, running_mean_, running_var_,
                    num_batches_tracked_, pre_mean_, pre_invstd_, training_,
                    momentum_, eps_, act_type_)
          : Dispatcher::Instance()
                .Call<
                    std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                    {device, "BatchNorm2dAddForward"}, input, add_input, weight,
                    bias, running_mean_, running_var_, num_batches_tracked_,
                    training_, momentum_, eps_, act_type_);
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  if (!has_add_) {
    affine_ = input_tensors.size() == 3;
    const std::shared_ptr<Tensor> weight = affine_ ? input_tensors[1] : nullptr;
    const std::shared_ptr<Tensor> bias = affine_ ? input_tensors[2] : nullptr;
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
    return;
  }
  affine_ = input_tensors.size() == 4;
  const std::shared_ptr<Tensor> weight = affine_ ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bias = affine_ ? input_tensors[3] : nullptr;
  if (act_type_ == 0) {
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
  } else {
    ctx_.SaveForBackward(
        {input, weight, bias, save_mean, save_invstd, output_tensors[0]});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &save_mean = saved_tensors[3];
  const auto &save_invstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "BatchNorm2dBackward");

  auto device = input->GetDevice().type();
  if (!has_add_) {
    CHECK_EQ(saved_tensors.size(), 5);
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dBackward"}, input, weight, bias, save_mean,
                save_invstd, grad_output, training_, eps_, act_type_);
    if (affine_) {
      return {grad_input, grad_weight, grad_bias};
    }
    return {grad_input};
  }

  const bool need_grad_add =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  if (act_type_ == 0) {
    CHECK_EQ(saved_tensors.size(), 5);
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dBackward"}, input, weight, bias, save_mean,
                save_invstd, grad_output, training_, eps_, 0);
    const std::shared_ptr<Tensor> grad_add =
        need_grad_add ? grad_output : nullptr;
    if (affine_) {
      return {grad_input, grad_add, grad_weight, grad_bias};
    }
    return {grad_input, grad_add};
  }

  CHECK_EQ(saved_tensors.size(), 6);
  const auto &output = saved_tensors[5];
  auto [grad_input, grad_add, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dAddActBackward"}, input, output, weight,
              bias, save_mean, save_invstd, grad_output, training_, eps_,
              act_type_, need_grad_add);
  if (affine_) {
    return {grad_input, grad_add, grad_weight, grad_bias};
  }
  return {grad_input, grad_add};
}

FusedDepthwiseConv3x3BatchNorm2d::FusedDepthwiseConv3x3BatchNorm2d(
    int64_t stride, bool training, float momentum, float eps,
    std::shared_ptr<Tensor> running_mean, std::shared_ptr<Tensor> running_var,
    std::shared_ptr<Tensor> num_batches_tracked, int32_t act_type)
    : Function(kType),
      stride_(stride),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      act_type_(act_type) {}

std::vector<std::shared_ptr<Tensor>> FusedDepthwiseConv3x3BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 4);
  const auto input =
      EnsureContiguousNCHW(input_tensors[0], "FusedDwConv3x3BN::input");
  const auto dw_weight =
      EnsureContiguousNCHW(input_tensors[1], "FusedDwConv3x3BN::dw_weight");
  const std::shared_ptr<Tensor> bn_weight =
      input_tensors.size() == 4 ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bn_bias =
      input_tensors.size() == 4 ? input_tensors[3] : nullptr;

  auto device = input->GetDevice().type();
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "FusedDepthwiseConv3x3BNForward"}, input, dw_weight,
              bn_weight, bn_bias, running_mean_, running_var_,
              num_batches_tracked_, stride_, training_, momentum_, eps_,
              act_type_);
  return {output, save_mean, save_invstd};
}

void FusedDepthwiseConv3x3BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &dw_weight = input_tensors[1];
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  affine_ = input_tensors.size() == 4;
  const std::shared_ptr<Tensor> bn_weight =
      affine_ ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bn_bias = affine_ ? input_tensors[3] : nullptr;
  ctx_.SaveForBackward(
      {input, dw_weight, bn_weight, bn_bias, save_mean, save_invstd});
}

std::vector<std::shared_ptr<Tensor>> FusedDepthwiseConv3x3BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 6);
  const auto &input = saved_tensors[0];
  const auto &dw_weight = saved_tensors[1];
  const auto &bn_weight = saved_tensors[2];
  const auto &bn_bias = saved_tensors[3];
  const auto &save_mean = saved_tensors[4];
  const auto &save_invstd = saved_tensors[5];
  CHECK_GE(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "FusedDwConv3x3BN::Backward");

  const bool need_grad_input =
      ctx_.needs_input_grad().empty() || ctx_.needs_input_grad()[0];
  const bool need_grad_dw_weight =
      ctx_.needs_input_grad().size() <= 1 || ctx_.needs_input_grad()[1];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_dw_weight, grad_bn_weight, grad_bn_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "FusedDepthwiseConv3x3BNBackward"}, input, dw_weight,
              bn_weight, bn_bias, save_mean, save_invstd, grad_output, stride_,
              training_, eps_, act_type_, need_grad_input, need_grad_dw_weight);
  if (affine_) {
    return {grad_input, grad_dw_weight, grad_bn_weight, grad_bn_bias};
  }
  return {grad_input, grad_dw_weight};
}

FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d::
    FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d(
        int64_t stride, bool training, float momentum1, float eps1,
        std::shared_ptr<Tensor> running_mean1,
        std::shared_ptr<Tensor> running_var1,
        std::shared_ptr<Tensor> num_batches_tracked1, int32_t act1_type,
        bool affine1, float momentum2, float eps2,
        std::shared_ptr<Tensor> running_mean2,
        std::shared_ptr<Tensor> running_var2,
        std::shared_ptr<Tensor> num_batches_tracked2, int32_t act2_type,
        bool affine2, std::shared_ptr<Tensor> pre_mean1,
        std::shared_ptr<Tensor> pre_invstd1)
    : Function(kType),
      stride_(stride),
      training_(training),
      momentum1_(momentum1),
      eps1_(eps1),
      running_mean1_(std::move(running_mean1)),
      running_var1_(std::move(running_var1)),
      num_batches_tracked1_(std::move(num_batches_tracked1)),
      act1_type_(act1_type),
      affine1_(affine1),
      momentum2_(momentum2),
      eps2_(eps2),
      running_mean2_(std::move(running_mean2)),
      running_var2_(std::move(running_var2)),
      num_batches_tracked2_(std::move(num_batches_tracked2)),
      act2_type_(act2_type),
      affine2_(affine2),
      pre_mean1_(std::move(pre_mean1)),
      pre_invstd1_(std::move(pre_invstd1)) {}

std::vector<std::shared_ptr<Tensor>>
FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const size_t expected_size = 2 + (affine1_ ? 2U : 0U) + (affine2_ ? 2U : 0U);
  CHECK_EQ(input_tensors.size(), expected_size);
  const auto input =
      EnsureContiguousNCHW(input_tensors[0], "FusedBNActDwConv3x3BN::input");
  const auto dw_weight = EnsureContiguousNCHW(
      input_tensors[1], "FusedBNActDwConv3x3BN::dw_weight");
  size_t idx = 2;
  const std::shared_ptr<Tensor> bn1_weight =
      affine1_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn1_bias =
      affine1_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn2_weight =
      affine2_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn2_bias =
      affine2_ ? input_tensors[idx++] : nullptr;

  auto device = input->GetDevice().type();
  const bool use_pre1 =
      pre_mean1_ != nullptr && pre_invstd1_ != nullptr &&
      Dispatcher::Instance().HasKernel(
          {device, "FusedBNActDepthwiseConv3x3BNForwardWithPreStats"});
  auto [output, save_mean1, save_invstd1, save_mean2, save_invstd2] =
      use_pre1
          ? Dispatcher::Instance()
                .Call<
                    std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                    {device, "FusedBNActDepthwiseConv3x3BNForwardWithPreStats"},
                    input, dw_weight, bn1_weight, bn1_bias, running_mean1_,
                    running_var1_, num_batches_tracked1_, pre_mean1_,
                    pre_invstd1_, bn2_weight, bn2_bias, running_mean2_,
                    running_var2_, num_batches_tracked2_, stride_, training_,
                    momentum1_, eps1_, act1_type_, momentum2_, eps2_,
                    act2_type_)
          : Dispatcher::Instance()
                .Call<
                    std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                    {device, "FusedBNActDepthwiseConv3x3BNForward"}, input,
                    dw_weight, bn1_weight, bn1_bias, running_mean1_,
                    running_var1_, num_batches_tracked1_, bn2_weight, bn2_bias,
                    running_mean2_, running_var2_, num_batches_tracked2_,
                    stride_, training_, momentum1_, eps1_, act1_type_,
                    momentum2_, eps2_, act2_type_);
  return {output, save_mean1, save_invstd1, save_mean2, save_invstd2};
}

void FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 5);
  const auto &input = input_tensors[0];
  const auto &dw_weight = input_tensors[1];
  size_t idx = 2;
  const std::shared_ptr<Tensor> bn1_weight =
      affine1_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn1_bias =
      affine1_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn2_weight =
      affine2_ ? input_tensors[idx++] : nullptr;
  const std::shared_ptr<Tensor> bn2_bias =
      affine2_ ? input_tensors[idx++] : nullptr;
  const auto &save_mean1 = output_tensors[1];
  const auto &save_invstd1 = output_tensors[2];
  const auto &save_mean2 = output_tensors[3];
  const auto &save_invstd2 = output_tensors[4];
  ctx_.MarkNonDifferentiable(
      {save_mean1, save_invstd1, save_mean2, save_invstd2});
  ctx_.SaveForBackward({input, dw_weight, bn1_weight, bn1_bias, bn2_weight,
                        bn2_bias, save_mean1, save_invstd1, save_mean2,
                        save_invstd2});
}

std::vector<std::shared_ptr<Tensor>>
FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 10);
  const auto &input = saved_tensors[0];
  const auto &dw_weight = saved_tensors[1];
  const auto &bn1_weight = saved_tensors[2];
  const auto &bn1_bias = saved_tensors[3];
  const auto &bn2_weight = saved_tensors[4];
  const auto &bn2_bias = saved_tensors[5];
  const auto &save_mean1 = saved_tensors[6];
  const auto &save_invstd1 = saved_tensors[7];
  const auto &save_mean2 = saved_tensors[8];
  const auto &save_invstd2 = saved_tensors[9];
  CHECK_GE(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "FusedBNActDwConv3x3BN::Backward");

  const bool need_grad_input =
      ctx_.needs_input_grad().empty() || ctx_.needs_input_grad()[0];
  const bool need_grad_dw_weight =
      ctx_.needs_input_grad().size() <= 1 || ctx_.needs_input_grad()[1];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_dw_weight, grad_bn1_weight, grad_bn1_bias,
        grad_bn2_weight, grad_bn2_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "FusedBNActDepthwiseConv3x3BNBackward"}, input,
              dw_weight, bn1_weight, bn1_bias, bn2_weight, bn2_bias, save_mean1,
              save_invstd1, save_mean2, save_invstd2, grad_output, stride_,
              training_, eps1_, act1_type_, eps2_, act2_type_, need_grad_input,
              need_grad_dw_weight);
  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(2 + (affine1_ ? 2U : 0U) + (affine2_ ? 2U : 0U));
  grads.push_back(grad_input);
  grads.push_back(grad_dw_weight);
  if (affine1_) {
    grads.push_back(grad_bn1_weight);
    grads.push_back(grad_bn1_bias);
  }
  if (affine2_) {
    grads.push_back(grad_bn2_weight);
    grads.push_back(grad_bn2_bias);
  }
  return grads;
}

FusedBatchNorm2dReLUConv3x3::FusedBatchNorm2dReLUConv3x3(
    bool training, float momentum, float eps,
    std::shared_ptr<Tensor> running_mean, std::shared_ptr<Tensor> running_var,
    std::shared_ptr<Tensor> num_batches_tracked,
    std::shared_ptr<Tensor> pre_mean, std::shared_ptr<Tensor> pre_invstd,
    std::shared_ptr<Tensor> post_running_mean,
    std::shared_ptr<Tensor> post_running_var,
    std::shared_ptr<Tensor> post_num_batches_tracked, float post_momentum,
    float post_eps, bool fuse_post_bn_stats)
    : Function(kType),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      pre_mean_(std::move(pre_mean)),
      pre_invstd_(std::move(pre_invstd)),
      post_running_mean_(std::move(post_running_mean)),
      post_running_var_(std::move(post_running_var)),
      post_num_batches_tracked_(std::move(post_num_batches_tracked)),
      post_momentum_(post_momentum),
      post_eps_(post_eps),
      fuse_post_bn_stats_(fuse_post_bn_stats) {}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBatchNorm2dReLUConv3x3::TakePostBnStats() {
  return {std::move(post_save_mean_), std::move(post_save_invstd_)};
}

std::vector<std::shared_ptr<Tensor>> FusedBatchNorm2dReLUConv3x3::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 4);
  const auto input =
      EnsureContiguousNCHW(input_tensors[0], "FusedBNReLUConv3x3::input");
  auto conv_weight =
      EnsureContiguousNCHW(input_tensors[1], "FusedBNReLUConv3x3::conv_weight");
  const std::shared_ptr<Tensor> bn_weight =
      input_tensors.size() == 4 ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bn_bias =
      input_tensors.size() == 4 ? input_tensors[3] : nullptr;

  // Reuse optimizer-maintained BF16 shadow weight when under BF16 autocast so
  // Forward & Backward avoid redundant FP32->BF16 casts on every step while
  // keeping bn_weight / bn_bias in FP32.
  active_conv_weight_ = conv_weight;
  const auto &ac = ctx_.forward_autocast_context();
  if (ac.enabled && input->Dtype() == DataType::kBFLOAT16 &&
      conv_weight->Dtype() == DataType::kFLOAT32) {
    if (ac.shadow_cast_map != nullptr) {
      auto it = ac.shadow_cast_map->find(input_tensors[1].get());
      if (it != ac.shadow_cast_map->end() && it->second &&
          it->second->Dtype() == DataType::kBFLOAT16 &&
          it->second->GetDevice() == conv_weight->GetDevice()) {
        active_conv_weight_ = it->second;
      }
    }
    if (active_conv_weight_->Dtype() != DataType::kBFLOAT16) {
      active_conv_weight_ =
          std::make_shared<Tensor>(conv_weight->To(DataType::kBFLOAT16));
    }
  }

  cached_v_.reset();
  post_save_mean_.reset();
  post_save_invstd_.reset();
  auto device = input->GetDevice().type();
  const bool use_ext = ((pre_mean_ != nullptr && pre_invstd_ != nullptr) ||
                        fuse_post_bn_stats_) &&
                       Dispatcher::Instance().HasKernel(
                           {device, "FusedBNReLUConv3x3ForwardWithPreStats"});
  if (use_ext) {
    auto [output, save_mean, save_invstd, cached_v, post_sm, post_si] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "FusedBNReLUConv3x3ForwardWithPreStats"}, input,
                active_conv_weight_, bn_weight, bn_bias, running_mean_,
                running_var_, num_batches_tracked_, pre_mean_, pre_invstd_,
                training_, momentum_, eps_, post_running_mean_,
                post_running_var_, post_num_batches_tracked_, post_momentum_,
                post_eps_, fuse_post_bn_stats_);
    cached_v_ = std::move(cached_v);
    post_save_mean_ = std::move(post_sm);
    post_save_invstd_ = std::move(post_si);
    return {output, save_mean, save_invstd};
  }
  auto [output, save_mean, save_invstd, cached_v] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "FusedBNReLUConv3x3Forward"}, input, active_conv_weight_,
              bn_weight, bn_bias, running_mean_, running_var_,
              num_batches_tracked_, training_, momentum_, eps_);
  cached_v_ = std::move(cached_v);
  return {output, save_mean, save_invstd};
}

void FusedBatchNorm2dReLUConv3x3::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &conv_weight =
      active_conv_weight_ ? active_conv_weight_ : input_tensors[1];
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  affine_ = input_tensors.size() == 4;
  const std::shared_ptr<Tensor> bn_weight =
      affine_ ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bn_bias = affine_ ? input_tensors[3] : nullptr;
  ctx_.SaveForBackward({input, conv_weight, bn_weight, bn_bias, save_mean,
                        save_invstd, cached_v_});
  cached_v_.reset();
  active_conv_weight_.reset();
}

std::vector<std::shared_ptr<Tensor>> FusedBatchNorm2dReLUConv3x3::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 7);
  const auto &input = saved_tensors[0];
  const auto &conv_weight = saved_tensors[1];
  const auto &bn_weight = saved_tensors[2];
  const auto &bn_bias = saved_tensors[3];
  const auto &save_mean = saved_tensors[4];
  const auto &save_invstd = saved_tensors[5];
  const auto &cached_v = saved_tensors[6];
  CHECK_GE(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "FusedBNReLUConv3x3::Backward");

  const bool need_grad_input =
      ctx_.needs_input_grad().empty() || ctx_.needs_input_grad()[0];
  const bool need_grad_conv_weight =
      ctx_.needs_input_grad().size() <= 1 || ctx_.needs_input_grad()[1];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_conv_weight, grad_bn_weight, grad_bn_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "FusedBNReLUConv3x3Backward"}, input, conv_weight,
              bn_weight, bn_bias, save_mean, save_invstd, cached_v, grad_output,
              training_, eps_, need_grad_input, need_grad_conv_weight);
  if (affine_) {
    return {grad_input, grad_conv_weight, grad_bn_weight, grad_bn_bias};
  }
  return {grad_input, grad_conv_weight};
}
}  // namespace infini_train::autograd
