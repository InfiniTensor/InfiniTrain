#include "infini_train/include/autograd/normalization.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

bool IsExternalBackend(Device::DeviceType dev_type) {
  return dev_type != Device::DeviceType::kCPU &&
         dev_type != Device::DeviceType::kCUDA;
}

std::shared_ptr<Tensor> ReshapeContiguousAlias(
    const std::shared_ptr<Tensor> &tensor, const std::vector<int64_t> &dims) {
  return std::make_shared<Tensor>(tensor->GetStorage(), tensor->StorageOffset(),
                                  dims, ComputeContiguousStrides(dims),
                                  tensor->Dtype());
}

std::shared_ptr<Tensor> GuardExternalBackend(
    const std::shared_ptr<Tensor> &tensor, const char *op_name) {
  if (!tensor) {
    return tensor;
  }
  if (IsExternalBackend(tensor->GetDevice().type())) {
    return tensor->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  }
  if (!tensor->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit(op_name);
  }
  return tensor;
}

std::optional<DataType> FilterHalfDtype(std::optional<DataType> dt,
                                        DataType base_dtype) {
  if (!dt.has_value() || *dt == base_dtype) {
    return std::nullopt;
  }
  if (*dt == DataType::kBFLOAT16 || *dt == DataType::kFLOAT16) {
    return dt;
  }
  return std::nullopt;
}

std::shared_ptr<Tensor> CloneContiguous(const std::shared_ptr<Tensor> &t) {
  auto cloned = std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
  cloned->CopyFrom(t);
  return cloned;
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  auto input = GuardExternalBackend(input_tensors[0], "LayerNormForward");
  auto weight = GuardExternalBackend(input_tensors[1], "LayerNormForward");
  auto bias = GuardExternalBackend(input_tensors[2], "LayerNormForward");

  const auto device = input->GetDevice().type();
  const auto orig_dims = input->Dims();
  const bool reshape_3d = IsExternalBackend(device) && orig_dims.size() != 3;
  std::vector<int64_t> outer_dims;
  int64_t outer = 0;
  if (reshape_3d) {
    CHECK_GE(orig_dims.size(), 1U);
    outer_dims.assign(orig_dims.begin(), orig_dims.end() - 1);
    outer = ComputeNumElements(outer_dims);
    input = ReshapeContiguousAlias(input, {outer, 1, orig_dims.back()});
  }

  std::shared_ptr<Tensor> output;
  std::shared_ptr<Tensor> mean;
  std::shared_ptr<Tensor> rstd;
  auto &disp = Dispatcher::Instance();
  if (out_dtype_.has_value() && *out_dtype_ != input->Dtype() &&
      !IsExternalBackend(device) &&
      disp.HasKernel({device, "LayerNormForwardWithDtype"})) {
    const DataType target_dtype = *out_dtype_;
    std::tie(output, mean, rstd) =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
            {device, "LayerNormForwardWithDtype"}, input, weight, bias, eps_,
            target_dtype);
  } else {
    std::tie(output, mean, rstd) =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
            {device, "LayerNormForward"}, input, weight, bias, eps_);
  }

  if (reshape_3d) {
    output = ReshapeContiguousAlias(output, orig_dims);
    const auto outer_size = static_cast<size_t>(outer);
    if (mean && mean->NumElements() == outer_size) {
      mean = ReshapeContiguousAlias(mean, outer_dims);
    }
    if (rstd && rstd->NumElements() == outer_size) {
      rstd = ReshapeContiguousAlias(rstd, outer_dims);
    }
  }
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
  auto input = GuardExternalBackend(saved_tensors[0], "LayerNormBackward");
  auto weight = GuardExternalBackend(saved_tensors[1], "LayerNormBackward");
  auto bias = GuardExternalBackend(saved_tensors[2], "LayerNormBackward");
  auto mean = GuardExternalBackend(saved_tensors[3], "LayerNormBackward");
  auto rstd = GuardExternalBackend(saved_tensors[4], "LayerNormBackward");
  CHECK_GE(grad_outputs.size(), 1);
  auto grad_output = GuardExternalBackend(grad_outputs[0], "LayerNormBackward");

  const auto device = input->GetDevice().type();
  const auto orig_dims = input->Dims();
  const bool reshape_3d = IsExternalBackend(device) && orig_dims.size() != 3;
  if (reshape_3d) {
    CHECK_GE(orig_dims.size(), 1U);
    const int64_t outer = ComputeNumElements(
        std::vector<int64_t>(orig_dims.begin(), orig_dims.end() - 1));
    const std::vector<int64_t> dims_3d{outer, 1, orig_dims.back()};
    const std::vector<int64_t> stat_dims_2d{outer, 1};
    input = ReshapeContiguousAlias(input, dims_3d);
    grad_output = ReshapeContiguousAlias(grad_output, dims_3d);
    const auto outer_size = static_cast<size_t>(outer);
    if (mean && mean->NumElements() == outer_size) {
      mean = ReshapeContiguousAlias(mean, stat_dims_2d);
    }
    if (rstd && rstd->NumElements() == outer_size) {
      rstd = ReshapeContiguousAlias(rstd, stat_dims_2d);
    }
  }

  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"}, input, weight, bias, mean, rstd,
              grad_output);

  if (reshape_3d && grad_input) {
    grad_input = ReshapeContiguousAlias(grad_input, orig_dims);
  }
  return {grad_input, grad_weight, grad_bias};
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  auto input = GuardExternalBackend(input_tensors[0], "RMSNormForward");
  auto weight = GuardExternalBackend(input_tensors[1], "RMSNormForward");

  const auto device = input->GetDevice().type();
  const DataType promoted = PromoteDataTypes(input->Dtype(), weight->Dtype());
  std::shared_ptr<Tensor> output;
  std::shared_ptr<Tensor> rstd;
  auto &disp = Dispatcher::Instance();
  if (out_dtype_.has_value() && *out_dtype_ != promoted &&
      !IsExternalBackend(device) &&
      disp.HasKernel({device, "RMSNormForwardWithDtype"})) {
    const DataType target_dtype = *out_dtype_;
    std::tie(output, rstd) =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {device, "RMSNormForwardWithDtype"}, input, weight, eps_,
            target_dtype);
  } else {
    std::tie(output, rstd) =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {device, "RMSNormForward"}, input, weight, eps_);
  }
  return {output, rstd};
}

void RMSNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &rstd = output_tensors[1];
  ctx_.MarkNonDifferentiable({rstd});
  ctx_.SaveForBackward({input, weight, rstd});
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 3);
  auto input = GuardExternalBackend(saved_tensors[0], "RMSNormBackward");
  auto weight = GuardExternalBackend(saved_tensors[1], "RMSNormBackward");
  auto rstd = GuardExternalBackend(saved_tensors[2], "RMSNormBackward");
  CHECK_GE(grad_outputs.size(), 1);
  auto grad_output = GuardExternalBackend(grad_outputs[0], "RMSNormBackward");

  const auto device = input->GetDevice().type();
  auto [grad_input, grad_weight] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "RMSNormBackward"}, input, weight, rstd, grad_output);
  return {grad_input, grad_weight};
}

std::vector<std::shared_ptr<Tensor>> ResidualAddRMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3U);
  auto residual = input_tensors[0];
  auto hidden = input_tensors[1];
  auto weight = input_tensors[2];
  CHECK(residual->Dims() == hidden->Dims());
  const DataType res_dtype =
      PromoteDataTypes(residual->Dtype(), hidden->Dtype());
  const DataType promoted = PromoteDataTypes(res_dtype, weight->Dtype());
  const DataType target_dtype = out_dtype_.value_or(promoted);
  const auto device = residual->GetDevice().type();
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    residual = residual->EnsureContiguous("ResidualAddRMSNormForward",
                                          FallbackReason::kForcedByEnv);
    hidden = hidden->EnsureContiguous("ResidualAddRMSNormForward",
                                      FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("ResidualAddRMSNormForward",
                                      FallbackReason::kForcedByEnv);
  }
  auto [out_res, out_norm, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "ResidualAddRMSNormForward"}, residual, hidden, weight,
              eps_, target_dtype);
  return {out_res, out_norm, rstd};
}

void ResidualAddRMSNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3U);
  if (return_residual_) {
    ctx_.MarkNonDifferentiable({output_tensors[2]});
  } else {
    ctx_.MarkNonDifferentiable({output_tensors[0], output_tensors[2]});
  }
  out_res_is_cuda_fp32_ = output_tensors[0] &&
                          output_tensors[0]->GetDevice().IsCUDA() &&
                          output_tensors[0]->Dtype() == DataType::kFLOAT32;
  ctx_.SaveForBackward(
      {output_tensors[0], input_tensors[2], output_tensors[2]});
}

std::vector<std::shared_ptr<Tensor>> ResidualAddRMSNorm::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 3U);
  auto out_res = saved[0];
  auto weight = saved[1];
  auto rstd = saved[2];
  CHECK_GE(grad_outputs.size(), 2U);
  auto grad_res = grad_outputs[0];
  auto grad_norm = grad_outputs[1];
  CHECK(grad_norm != nullptr);

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    out_res = out_res->EnsureContiguous("ResidualAddRMSNormBackward",
                                        FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("ResidualAddRMSNormBackward",
                                      FallbackReason::kForcedByEnv);
    rstd = rstd->EnsureContiguous("ResidualAddRMSNormBackward",
                                  FallbackReason::kForcedByEnv);
    grad_norm = grad_norm->EnsureContiguous("ResidualAddRMSNormBackward",
                                            FallbackReason::kForcedByEnv);
    if (grad_res) {
      grad_res = grad_res->EnsureContiguous("ResidualAddRMSNormBackward",
                                            FallbackReason::kForcedByEnv);
    }
  }

  DataType res_grad_dtype = PromoteDataTypes(
      out_res->Dtype(), PromoteDataTypes(weight->Dtype(), grad_norm->Dtype()));
  if (grad_res) {
    res_grad_dtype = PromoteDataTypes(res_grad_dtype, grad_res->Dtype());
  }

  const auto &needs = ctx_.needs_input_grad();
  const bool need_0 = needs.size() != 3U || needs[0];
  const bool need_1 = needs.size() != 3U || needs[1];

  std::optional<DataType> c0;
  std::optional<DataType> c1;
  std::optional<DataType> aux_dt;
  if (use_engine_hints && !HasBackwardPostHooks()) {
    if (need_0) {
      c0 = FilterHalfDtype(ConsumerGradInputDtype(0), res_grad_dtype);
    }
    if (need_1) {
      c1 = FilterHalfDtype(ConsumerGradInputDtype(1), res_grad_dtype);
    }
    if (c1.has_value()) {
      aux_dt = c1;
    } else if (c0.has_value()) {
      aux_dt = c0;
    }
  }

  // grad_res is unique when grad_outputs[0] + local `grad_res` == 2 refs
  // (or 1 if `grad_res` was re-allocated via EnsureContiguous above).
  const bool grad_res_unique =
      grad_res && grad_res->GetStorage() &&
      grad_res->GetStorage().use_count() == 1 &&
      ((grad_res.get() == grad_outputs[0].get() && grad_res.use_count() == 2) ||
       (grad_res.get() != grad_outputs[0].get() && grad_res.use_count() == 1));
  const bool allow_inplace = use_engine_hints && grad_res_unique &&
                             grad_res->Dtype() == res_grad_dtype &&
                             grad_res->IsContiguous() &&
                             !HasBackwardPostHooks();

  const bool emit_aux = aux_dt.has_value();
  const DataType aux_dtype_arg = aux_dt.value_or(res_grad_dtype);
  const auto device = grad_norm->GetDevice().type();
  auto [grad_res_total, grad_weight, grad_aux] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "ResidualAddRMSNormBackward"}, out_res, weight, rstd,
              grad_norm, grad_res, emit_aux, aux_dtype_arg, allow_inplace);

  std::shared_ptr<Tensor> g0;
  std::shared_ptr<Tensor> g1;
  if (need_0) {
    g0 = (grad_aux && c0 == aux_dt) ? grad_aux : grad_res_total;
  }
  if (need_1) {
    g1 = (grad_aux && c1 == aux_dt) ? grad_aux : grad_res_total;
  }
  if (!use_engine_hints && g0 && g1 && g0.get() == g1.get()) {
    g1 = CloneContiguous(g1);
  }
  return {std::move(g0), std::move(g1), std::move(grad_weight)};
}

std::vector<std::shared_ptr<Tensor>> ResidualAddRMSNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::optional<DataType> ResidualAddRMSNorm::RequiredGradOutputDtype(
    int output_idx, int /*depth*/) const {
  if (output_idx != 1 || HasBackwardPostHooks() || !out_dtype_.has_value()) {
    return std::nullopt;
  }
  if (*out_dtype_ != DataType::kBFLOAT16 && *out_dtype_ != DataType::kFLOAT16) {
    return std::nullopt;
  }
  return out_res_is_cuda_fp32_ ? out_dtype_ : std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> ResidualAddRMSNorm::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}

std::vector<std::shared_ptr<Tensor>> ResidualAddLayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 4U);
  auto residual = input_tensors[0];
  auto hidden = input_tensors[1];
  auto weight = input_tensors[2];
  auto bias = input_tensors[3];
  CHECK(residual->Dims() == hidden->Dims());
  const DataType res_dtype =
      PromoteDataTypes(residual->Dtype(), hidden->Dtype());
  const DataType promoted = PromoteDataTypes(
      res_dtype, PromoteDataTypes(weight->Dtype(), bias->Dtype()));
  const DataType target_dtype = out_dtype_.value_or(promoted);
  const auto device = residual->GetDevice().type();
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    residual = residual->EnsureContiguous("ResidualAddLayerNormForward",
                                          FallbackReason::kForcedByEnv);
    hidden = hidden->EnsureContiguous("ResidualAddLayerNormForward",
                                      FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("ResidualAddLayerNormForward",
                                      FallbackReason::kForcedByEnv);
    bias = bias->EnsureContiguous("ResidualAddLayerNormForward",
                                  FallbackReason::kForcedByEnv);
  }
  auto [out_res, out_norm, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "ResidualAddLayerNormForward"}, residual, hidden, weight,
              bias, eps_, target_dtype);
  return {out_res, out_norm, mean, rstd};
}

void ResidualAddLayerNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 4U);
  if (return_residual_) {
    ctx_.MarkNonDifferentiable({output_tensors[2], output_tensors[3]});
  } else {
    ctx_.MarkNonDifferentiable(
        {output_tensors[0], output_tensors[2], output_tensors[3]});
  }
  out_res_is_cuda_fp32_ = output_tensors[0] &&
                          output_tensors[0]->GetDevice().IsCUDA() &&
                          output_tensors[0]->Dtype() == DataType::kFLOAT32;
  ctx_.SaveForBackward({output_tensors[0], input_tensors[2], input_tensors[3],
                        output_tensors[2], output_tensors[3]});
}

std::vector<std::shared_ptr<Tensor>> ResidualAddLayerNorm::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 5U);
  auto out_res = saved[0];
  auto weight = saved[1];
  auto bias = saved[2];
  auto mean = saved[3];
  auto rstd = saved[4];
  CHECK_GE(grad_outputs.size(), 2U);
  auto grad_res = grad_outputs[0];
  auto grad_norm = grad_outputs[1];
  CHECK(grad_norm != nullptr);

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    out_res = out_res->EnsureContiguous("ResidualAddLayerNormBackward",
                                        FallbackReason::kForcedByEnv);
    weight = weight->EnsureContiguous("ResidualAddLayerNormBackward",
                                      FallbackReason::kForcedByEnv);
    bias = bias->EnsureContiguous("ResidualAddLayerNormBackward",
                                  FallbackReason::kForcedByEnv);
    mean = mean->EnsureContiguous("ResidualAddLayerNormBackward",
                                  FallbackReason::kForcedByEnv);
    rstd = rstd->EnsureContiguous("ResidualAddLayerNormBackward",
                                  FallbackReason::kForcedByEnv);
    grad_norm = grad_norm->EnsureContiguous("ResidualAddLayerNormBackward",
                                            FallbackReason::kForcedByEnv);
    if (grad_res) {
      grad_res = grad_res->EnsureContiguous("ResidualAddLayerNormBackward",
                                            FallbackReason::kForcedByEnv);
    }
  }

  DataType res_grad_dtype = PromoteDataTypes(
      out_res->Dtype(),
      PromoteDataTypes(weight->Dtype(),
                       PromoteDataTypes(bias->Dtype(), grad_norm->Dtype())));
  if (grad_res) {
    res_grad_dtype = PromoteDataTypes(res_grad_dtype, grad_res->Dtype());
  }

  const auto &needs = ctx_.needs_input_grad();
  const bool need_0 = needs.size() != 4U || needs[0];
  const bool need_1 = needs.size() != 4U || needs[1];

  std::optional<DataType> c0;
  std::optional<DataType> c1;
  std::optional<DataType> aux_dt;
  if (use_engine_hints && !HasBackwardPostHooks()) {
    if (need_0) {
      c0 = FilterHalfDtype(ConsumerGradInputDtype(0), res_grad_dtype);
    }
    if (need_1) {
      c1 = FilterHalfDtype(ConsumerGradInputDtype(1), res_grad_dtype);
    }
    if (c1.has_value()) {
      aux_dt = c1;
    } else if (c0.has_value()) {
      aux_dt = c0;
    }
  }

  const bool grad_res_unique =
      grad_res && grad_res->GetStorage() &&
      grad_res->GetStorage().use_count() == 1 &&
      ((grad_res.get() == grad_outputs[0].get() && grad_res.use_count() == 2) ||
       (grad_res.get() != grad_outputs[0].get() && grad_res.use_count() == 1));
  const bool allow_inplace = use_engine_hints && grad_res_unique &&
                             grad_res->Dtype() == res_grad_dtype &&
                             grad_res->IsContiguous() &&
                             !HasBackwardPostHooks();

  const bool emit_aux = aux_dt.has_value();
  const DataType aux_dtype_arg = aux_dt.value_or(res_grad_dtype);
  const auto device = grad_norm->GetDevice().type();
  auto [grad_res_total, grad_weight, grad_bias, grad_aux] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "ResidualAddLayerNormBackward"}, out_res, weight, bias,
              mean, rstd, grad_norm, grad_res, emit_aux, aux_dtype_arg,
              allow_inplace);

  std::shared_ptr<Tensor> g0;
  std::shared_ptr<Tensor> g1;
  if (need_0) {
    g0 = (grad_aux && c0 == aux_dt) ? grad_aux : grad_res_total;
  }
  if (need_1) {
    g1 = (grad_aux && c1 == aux_dt) ? grad_aux : grad_res_total;
  }
  if (!use_engine_hints && g0 && g1 && g0.get() == g1.get()) {
    g1 = CloneContiguous(g1);
  }
  return {std::move(g0), std::move(g1), std::move(grad_weight),
          std::move(grad_bias)};
}

std::vector<std::shared_ptr<Tensor>> ResidualAddLayerNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::optional<DataType> ResidualAddLayerNorm::RequiredGradOutputDtype(
    int output_idx, int /*depth*/) const {
  if (output_idx != 1 || HasBackwardPostHooks() || !out_dtype_.has_value()) {
    return std::nullopt;
  }
  if (*out_dtype_ != DataType::kBFLOAT16 && *out_dtype_ != DataType::kFLOAT16) {
    return std::nullopt;
  }
  return out_res_is_cuda_fp32_ ? out_dtype_ : std::nullopt;
}

std::vector<std::shared_ptr<Tensor>> ResidualAddLayerNorm::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}
}  // namespace infini_train::autograd
