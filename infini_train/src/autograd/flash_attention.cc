#include "infini_train/include/autograd/flash_attention.h"

#include <stddef.h>

#include <memory>
#include <optional>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> FlashAttention::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1U || input_tensors.size() == 3U);
  packed_qkv_ = (input_tensors.size() == 1U);
  const auto device = input_tensors[0]->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  if (packed_qkv_) {
    auto [out, lse] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {device, "FlashAttentionForwardPacked"}, input_tensors[0], n_head_,
            n_kv_head_, head_dim_, scale_, is_causal_);
    return {std::move(out), std::move(lse)};
  }
  auto [out, lse] =
      disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          {device, "FlashAttentionForward"}, input_tensors[0], input_tensors[1],
          input_tensors[2], scale_, is_causal_);
  return {std::move(out), std::move(lse)};
}

void FlashAttention::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2U);
  const auto &out = output_tensors[0];
  const auto &lse = output_tensors[1];
  input_is_cuda_bf16_ = !input_tensors.empty() && input_tensors[0] &&
                        input_tensors[0]->GetDevice().IsCUDA() &&
                        input_tensors[0]->Dtype() == DataType::kBFLOAT16;
  ctx_.MarkNonDifferentiable({lse});
  if (packed_qkv_) {
    ctx_.SaveForBackward({input_tensors[0], out, lse});
  } else {
    ctx_.SaveForBackward(
        {input_tensors[0], input_tensors[1], input_tensors[2], out, lse});
  }
}

std::vector<std::shared_ptr<Tensor>> FlashAttention::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GE(grad_outputs.size(), 1U);
  const auto &grad_out = grad_outputs[0];
  CHECK(grad_out != nullptr);
  const auto saved = ctx_.GetSavedTensors();
  const auto device = grad_out->GetDevice().type();
  auto &disp = Dispatcher::Instance();
  if (packed_qkv_) {
    CHECK_EQ(saved.size(), 3U);
    auto grad_qkv = disp.Call<std::shared_ptr<Tensor>>(
        {device, "FlashAttentionBackwardPacked"}, saved[0], saved[1], saved[2],
        grad_out, n_head_, n_kv_head_, head_dim_, scale_, is_causal_);
    return {std::move(grad_qkv)};
  }
  CHECK_EQ(saved.size(), 5U);
  auto [grad_q, grad_k, grad_v] =
      disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
          {device, "FlashAttentionBackward"}, saved[0], saved[1], saved[2],
          saved[3], saved[4], grad_out, scale_, is_causal_);
  return {std::move(grad_q), std::move(grad_k), std::move(grad_v)};
}

std::optional<DataType> FlashAttention::RequiredGradOutputDtype(
    int output_idx, int /*depth*/) const {
  if (output_idx != 0 || HasBackwardPostHooks()) {
    return std::nullopt;
  }
  return input_is_cuda_bf16_ ? std::optional<DataType>(DataType::kBFLOAT16)
                             : std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> RotaryFlashAttention::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2U || input_tensors.size() == 4U);
  has_qk_norm_ = (input_tensors.size() == 4U);
  const auto &qkv = input_tensors[0];
  const auto &freqs_cis = input_tensors[1];
  CHECK(!freqs_cis->requires_grad())
      << "RotaryFlashAttention does not support gradients for freqs_cis";
  std::shared_ptr<Tensor> qw = has_qk_norm_ ? input_tensors[2] : nullptr;
  std::shared_ptr<Tensor> kw = has_qk_norm_ ? input_tensors[3] : nullptr;
  const auto device = qkv->GetDevice().type();
  auto [out, lse, qk_rot, rstd_qk] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "RotaryFlashAttentionForward"}, qkv, freqs_cis, qw, kw,
              n_head_, n_kv_head_, head_dim_, scale_, norm_eps_,
              rotary_interleaved_, is_causal_);
  if (has_qk_norm_) {
    return {std::move(out), std::move(lse), std::move(qk_rot),
            std::move(rstd_qk)};
  }
  return {std::move(out), std::move(lse), std::move(qk_rot)};
}

void RotaryFlashAttention::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  input_is_cuda_bf16_ = !input_tensors.empty() && input_tensors[0] &&
                        input_tensors[0]->GetDevice().IsCUDA() &&
                        input_tensors[0]->Dtype() == DataType::kBFLOAT16;
  if (has_qk_norm_) {
    CHECK_EQ(output_tensors.size(), 4U);
    ctx_.MarkNonDifferentiable(
        {output_tensors[1], output_tensors[2], output_tensors[3]});
    ctx_.SaveForBackward({input_tensors[0], input_tensors[1], input_tensors[2],
                          input_tensors[3], output_tensors[0],
                          output_tensors[1], output_tensors[2],
                          output_tensors[3]});
  } else {
    CHECK_EQ(output_tensors.size(), 3U);
    ctx_.MarkNonDifferentiable({output_tensors[1], output_tensors[2]});
    ctx_.SaveForBackward({input_tensors[0], input_tensors[1], output_tensors[0],
                          output_tensors[1], output_tensors[2]});
  }
}

std::vector<std::shared_ptr<Tensor>> RotaryFlashAttention::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GE(grad_outputs.size(), 1U);
  const auto &grad_out = grad_outputs[0];
  const size_t num_inputs = has_qk_norm_ ? 4U : 2U;
  if (!grad_out) {
    return std::vector<std::shared_ptr<Tensor>>(num_inputs, nullptr);
  }
  const auto &needs = ctx_.needs_input_grad();
  const bool need_qkv = needs.size() > 0U ? needs[0] : true;
  const bool need_qw = has_qk_norm_ && (needs.size() > 2U ? needs[2] : true);
  const bool need_kw = has_qk_norm_ && (needs.size() > 3U ? needs[3] : true);
  if (!need_qkv && !need_qw && !need_kw) {
    return std::vector<std::shared_ptr<Tensor>>(num_inputs, nullptr);
  }
  const auto saved = ctx_.GetSavedTensors();
  const auto device = grad_out->GetDevice().type();
  std::shared_ptr<Tensor> qkv;
  std::shared_ptr<Tensor> freqs_cis;
  std::shared_ptr<Tensor> qw;
  std::shared_ptr<Tensor> kw;
  std::shared_ptr<Tensor> out;
  std::shared_ptr<Tensor> lse;
  std::shared_ptr<Tensor> qk_rot;
  std::shared_ptr<Tensor> rstd_qk;
  if (has_qk_norm_) {
    CHECK_EQ(saved.size(), 8U);
    qkv = saved[0];
    freqs_cis = saved[1];
    qw = saved[2];
    kw = saved[3];
    out = saved[4];
    lse = saved[5];
    qk_rot = saved[6];
    rstd_qk = saved[7];
  } else {
    CHECK_EQ(saved.size(), 5U);
    qkv = saved[0];
    freqs_cis = saved[1];
    out = saved[2];
    lse = saved[3];
    qk_rot = saved[4];
  }
  auto [grad_qkv, grad_qw, grad_kw] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "RotaryFlashAttentionBackward"}, qkv, freqs_cis, qw, kw,
              out, lse, qk_rot, rstd_qk, grad_out, n_head_, n_kv_head_,
              head_dim_, scale_, rotary_interleaved_, is_causal_, need_qkv,
              need_qw, need_kw);
  if (has_qk_norm_) {
    return {std::move(grad_qkv), nullptr, std::move(grad_qw),
            std::move(grad_kw)};
  }
  return {std::move(grad_qkv), nullptr};
}

std::optional<DataType> RotaryFlashAttention::RequiredGradOutputDtype(
    int output_idx, int /*depth*/) const {
  if (output_idx != 0 || HasBackwardPostHooks()) {
    return std::nullopt;
  }
  return input_is_cuda_bf16_ ? std::optional<DataType>(DataType::kBFLOAT16)
                             : std::nullopt;
}

}  // namespace infini_train::autograd
