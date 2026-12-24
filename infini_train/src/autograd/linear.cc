#include "infini_train/include/autograd/linear.h"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <ostream>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/gemm_stride_helper.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace linear {
namespace {
std::shared_ptr<Tensor> PrepareLinearCpu(const std::shared_ptr<Tensor> &tensor,
                                         const char *op_name,
                                         const char *role) {
  if (tensor && !tensor->IsContiguous()) {
    FeedbackManager::Instance().RecordNativeStride(
        op_name, Device::DeviceType::kCPU, *tensor, role,
        "Native strided CPU linear execution");
  }
  return tensor;
}

std::shared_ptr<Tensor> PromoteDtypeIfNeeded(
    const std::shared_ptr<Tensor> &tensor, DataType target_dtype) {
  if (tensor->Dtype() == target_dtype) {
    return tensor;
  }
  return std::make_shared<Tensor>(tensor->To(target_dtype));
}
}  // namespace

std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                bool transpose,
                                const std::shared_ptr<Tensor> &bias) {
  const auto device = input->GetDevice().type();
  if (device == Device::DeviceType::kCPU) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearForward"},
        PrepareLinearCpu(input, "LinearForward", "input"),
        PrepareLinearCpu(weight, "LinearForward", "weight"), transpose,
        PrepareLinearCpu(bias, "LinearForward", "bias"));
  }
  if ((input->IsContiguous() && weight->IsContiguous() &&
       (!bias || bias->IsContiguous())) ||
      !Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearForward"}, input, weight, transpose, bias);
  }

  const auto &input_dims = input->Dims();
  const auto &weight_dims = weight->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(weight_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t in_features = input_dims.back();
  const int64_t out_features = weight_dims[transpose ? 0 : 1];
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  core::GemmMatrixLayout in_layout, w_layout;
  auto prep_in =
      core::PrepareGemmOperand(input, /*allow_batched=*/false, in_features,
                               "LinearForward", "input", &in_layout);
  auto prep_w = core::PrepareGemmOperand(weight, /*allow_batched=*/false,
                                         weight_dims.back(), "LinearForward",
                                         "weight", &w_layout);

  auto output_dims = input_dims;
  output_dims.back() = out_features;
  const auto dtype = prep_in->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  Dispatcher::Instance().Call<void>(
      {device, "Gemm"}, input->GetDevice(),
      core::BuildColMajorGemmParams(
          prep_in->DataPtr(), in_layout, /*want_left_trans=*/false,
          prep_w->DataPtr(), w_layout, /*want_right_trans=*/transpose,
          output->DataPtr(), bs, out_features, in_features, dtype, dtype));

  if (bias) {
    auto prep_bias =
        (device == Device::DeviceType::kPrivateUse1 && !bias->IsContiguous())
            ? FeedbackManager::Instance().EnsureContiguous(
                  bias, "LinearForward", "bias",
                  FallbackReason::kBackendUnsupportedLayout,
                  "PrivateUse1 bias add requires contiguous bias")
            : bias;
    output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "AddForward"}, output, prep_bias);
  }
  return output;
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  const auto device = grad_output->GetDevice().type();
  if (device == Device::DeviceType::kCPU) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearBackwardInput"},
        PrepareLinearCpu(weight, "LinearBackwardInput", "weight"),
        PrepareLinearCpu(grad_output, "LinearBackwardInput", "grad_output"),
        transpose, in_features, out_features, input_dims);
  }
  if ((weight->IsContiguous() && grad_output->IsContiguous()) ||
      !Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearBackwardInput"}, weight, grad_output, transpose,
        in_features, out_features, input_dims);
  }

  const auto &g_dims = grad_output->Dims();
  const int64_t bs = std::accumulate(g_dims.rbegin() + 1, g_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const auto compute_dtype = weight->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto g_prom = PromoteDtypeIfNeeded(grad_output, compute_dtype);

  core::GemmMatrixLayout g_layout, w_layout;
  auto prep_g =
      core::PrepareGemmOperand(g_prom, /*allow_batched=*/false, out_features,
                               "LinearBackwardInput", "grad_output", &g_layout);
  auto prep_w = core::PrepareGemmOperand(
      weight, /*allow_batched=*/false, weight->Dims().back(),
      "LinearBackwardInput", "weight", &w_layout);

  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());
  Dispatcher::Instance().Call<void>(
      {device, "Gemm"}, grad_output->GetDevice(),
      core::BuildColMajorGemmParams(
          prep_g->DataPtr(), g_layout, /*want_left_trans=*/false,
          prep_w->DataPtr(), w_layout, /*want_right_trans=*/!transpose,
          grad_input->DataPtr(), bs, in_features, out_features, compute_dtype,
          output_dtype));
  return grad_input;
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto device = grad_output->GetDevice().type();
  if (device == Device::DeviceType::kCPU) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearBackwardWeight"},
        PrepareLinearCpu(input, "LinearBackwardWeight", "input"),
        PrepareLinearCpu(grad_output, "LinearBackwardWeight", "grad_output"),
        transpose, in_features, out_features);
  }
  if ((input->IsContiguous() && grad_output->IsContiguous()) ||
      !Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "LinearBackwardWeight"}, input, grad_output, transpose,
        in_features, out_features);
  }

  const auto &in_dims = input->Dims();
  const int64_t bs = std::accumulate(in_dims.rbegin() + 1, in_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const auto compute_dtype = input->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto g_prom = PromoteDtypeIfNeeded(grad_output, compute_dtype);

  core::GemmMatrixLayout in_layout, g_layout;
  auto prep_in =
      core::PrepareGemmOperand(input, /*allow_batched=*/false, in_features,
                               "LinearBackwardWeight", "input", &in_layout);
  auto prep_g = core::PrepareGemmOperand(g_prom, /*allow_batched=*/false,
                                         out_features, "LinearBackwardWeight",
                                         "grad_output", &g_layout);

  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());

  if (transpose) {
    Dispatcher::Instance().Call<void>(
        {device, "Gemm"}, grad_output->GetDevice(),
        core::BuildColMajorGemmParams(
            prep_g->DataPtr(), g_layout, /*want_left_trans=*/true,
            prep_in->DataPtr(), in_layout, /*want_right_trans=*/false,
            grad_weight->DataPtr(), out_features, in_features, bs,
            compute_dtype, output_dtype));
  } else {
    Dispatcher::Instance().Call<void>(
        {device, "Gemm"}, grad_output->GetDevice(),
        core::BuildColMajorGemmParams(
            prep_in->DataPtr(), in_layout, /*want_left_trans=*/true,
            prep_g->DataPtr(), g_layout, /*want_right_trans=*/false,
            grad_weight->DataPtr(), in_features, out_features, bs,
            compute_dtype, output_dtype));
  }
  return grad_weight;
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_features) {
  const auto device = grad_output->GetDevice().type();
  std::shared_ptr<Tensor> prepared = grad_output;
  if (!grad_output->IsContiguous()) {
    if (device == Device::DeviceType::kCPU ||
        device == Device::DeviceType::kCUDA) {
      FeedbackManager::Instance().RecordNativeStride(
          "LinearBackwardBias", device, *grad_output, "grad_output",
          "Native strided LinearBackwardBias execution");
    } else {
      prepared = FeedbackManager::Instance().EnsureContiguous(
          grad_output, "LinearBackwardBias", "grad_output",
          FallbackReason::kBackendUnsupportedLayout,
          "PrivateUse1 LinearBackwardBias requires contiguous grad_output");
    }
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LinearBackwardBias"}, prepared, out_features);
}
}  // namespace linear

std::vector<std::shared_ptr<Tensor>> Linear::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors.size() == 3 ? input_tensors[2] : nullptr;

  return {linear::Forward(input, weight, /*transpose=*/true, bias)};
}

void Linear::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  // grad_input needs weight, grad_weight needs input
  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});

  bias_ = input_tensors.size() == 3;
  in_features_ = weight->Dims()[1];
  out_features_ = weight->Dims()[0];
  input_dims_ = input->Dims();
  input_device_ = input->GetDevice();
}

bool Linear::CanAcceptSplitGrad(int output_idx, int64_t split_dim,
                                size_t num_chunks) const {
  if (output_idx != 0 || input_dims_.empty() ||
      split_dim != static_cast<int64_t>(input_dims_.size()) - 1 ||
      num_chunks < 2 || dependencies_number() != 1 || has_backward_hooks() ||
      ctx_.needs_input_grad().empty() ||
      input_device_.type() == Device::DeviceType::kCPU ||
      !Dispatcher::Instance().HasKernel({input_device_.type(), "Gemm"})) {
    return false;
  }
  if (const char *env = std::getenv("INFINITRAIN_FORCE_SPLIT_LINEAR_FUSION")) {
    if (env[0] == '1') {
      return true;
    }
  }
  const bool need_grad_input = ctx_.needs_input_grad()[0];
  if (!need_grad_input) {
    // No beta=1.0 dgrad read-modify-write: chunked wgrad strictly wins.
    return true;
  }
  // Hardware cost-model gate: compare ConcatForward copy cost against the extra
  // (num_chunks - 1) beta=1.0 FP32 dgrad read-modify-write passes and GEMM
  // launch overhead.
  const int64_t bs =
      std::accumulate(input_dims_.rbegin() + 1, input_dims_.rend(), int64_t{1},
                      std::multiplies<int64_t>{});
  const auto &cost = core::GemmHardwareCostModel::Default();
  // ConcatForward reads + writes out_features elements (~145 GB/s effective
  // scalar Concat bandwidth on C550).
  const double concat_bytes = static_cast<double>(bs * out_features_) * 4.0;
  const double concat_us = cost.copy_base_us + concat_bytes / (145.0 * 1e3);
  // Each extra chunk incurs a full dgrad read+write (2 * bs * in_features * 4B)
  // plus launch/tile overhead.
  const double extra_chunks = static_cast<double>(num_chunks - 1);
  const double dgrad_rw_bytes =
      extra_chunks * 2.0 * static_cast<double>(bs * in_features_) * 4.0;
  const double split_overhead_us =
      extra_chunks * 2.0 * cost.launch_overhead_us +
      dgrad_rw_bytes / (320.0 * 1e3);
  return concat_us > split_overhead_us * 1.15;
}

void Linear::BackwardPartialSplitChunks(
    std::vector<std::shared_ptr<Tensor>> grad_chunks, int64_t split_dim,
    int output_idx) {
  CHECK_EQ(output_idx, 0);
  CHECK_EQ(split_dim, static_cast<int64_t>(input_dims_.size()) - 1);
  core::DeviceGuard guard(input_device_);

  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];

  const bool need_grad_input = ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  const bool need_grad_bias =
      bias_ && ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];

  const auto dev_type = input_device_.type();
  const int64_t bs =
      std::accumulate(input_dims_.rbegin() + 1, input_dims_.rend(), int64_t{1},
                      std::multiplies<int64_t>{});

  // Validate chunk widths sum to out_features_ and saved tensors are
  // contiguous.
  int64_t total_out = 0;
  for (const auto &ch : grad_chunks) {
    CHECK(ch != nullptr);
    total_out += ch->Dims().back();
  }
  const bool can_fuse =
      (total_out == out_features_) && (!need_grad_input || weight != nullptr) &&
      (!need_grad_weight || input != nullptr) &&
      (!weight || weight->IsContiguous()) &&
      (!input || input->IsContiguous()) &&
      (!weight || !input || weight->Dtype() == input->Dtype());

  if (!can_fuse) {
    auto cat = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev_type, "ConcatForward"}, grad_chunks, split_dim);
    BackwardPartial(std::move(cat), output_idx);
    return;
  }

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  {
    autograd::NoGradGuard no_grad;
    const DataType compute_dtype =
        weight ? weight->Dtype()
               : (input ? input->Dtype() : grad_chunks[0]->Dtype());
    const DataType output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
    const size_t compute_elem_sz = kDataTypeToSize.at(compute_dtype);
    const size_t out_elem_sz = kDataTypeToSize.at(output_dtype);

    if (need_grad_input) {
      grad_input =
          std::make_shared<Tensor>(input_dims_, output_dtype, input_device_);
    }
    if (need_grad_weight) {
      grad_weight = std::make_shared<Tensor>(
          std::vector<int64_t>{out_features_, in_features_}, output_dtype,
          input_device_);
    }
    if (need_grad_bias) {
      grad_bias =
          std::make_shared<Tensor>(std::vector<int64_t>{out_features_},
                                   grad_chunks[0]->Dtype(), input_device_);
    }

    int64_t feat_off = 0;
    for (size_t i = 0; i < grad_chunks.size(); ++i) {
      auto ch = grad_chunks[i];
      const int64_t c_i = ch->Dims().back();
      if (c_i == 0) {
        continue;
      }
      if (!ch->IsContiguous()) {
        ch = FeedbackManager::Instance().EnsureContiguous(
            ch, "SplitLinearBackward", "grad_chunk",
            FallbackReason::kBackendUnsupportedLayout,
            "SplitLinearBackward requires contiguous chunk gradient");
      }
      auto ch_gemm = linear::PromoteDtypeIfNeeded(ch, compute_dtype);

      if (need_grad_input) {
        const void *w_slice =
            static_cast<const uint8_t *>(weight->DataPtr()) +
            static_cast<size_t>(feat_off * in_features_) * compute_elem_sz;
        Dispatcher::Instance().Call<void>(
            {dev_type, "Gemm"}, input_device_,
            kernels::GemmParams{
                .trans_a = kernels::GemmTranspose::kNoTranspose,
                .trans_b = kernels::GemmTranspose::kNoTranspose,
                .m = static_cast<int>(in_features_),
                .n = static_cast<int>(bs),
                .k = static_cast<int>(c_i),
                .A = w_slice,
                .lda = static_cast<int>(in_features_),
                .B = ch_gemm->DataPtr(),
                .ldb = static_cast<int>(c_i),
                .C = grad_input->DataPtr(),
                .ldc = static_cast<int>(in_features_),
                .alpha = 1.0f,
                .beta = (feat_off == 0) ? 0.0f : 1.0f,
                .batch_count = 1,
                .input_dtype = compute_dtype,
                .output_dtype = output_dtype,
            });
      }

      if (need_grad_weight) {
        void *dw_slice =
            static_cast<uint8_t *>(grad_weight->DataPtr()) +
            static_cast<size_t>(feat_off * in_features_) * out_elem_sz;
        Dispatcher::Instance().Call<void>(
            {dev_type, "Gemm"}, input_device_,
            kernels::GemmParams{
                .trans_a = kernels::GemmTranspose::kNoTranspose,
                .trans_b = kernels::GemmTranspose::kTranspose,
                .m = static_cast<int>(in_features_),
                .n = static_cast<int>(c_i),
                .k = static_cast<int>(bs),
                .A = input->DataPtr(),
                .lda = static_cast<int>(in_features_),
                .B = ch_gemm->DataPtr(),
                .ldb = static_cast<int>(c_i),
                .C = dw_slice,
                .ldc = static_cast<int>(in_features_),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .input_dtype = compute_dtype,
                .output_dtype = output_dtype,
            });
      }

      if (need_grad_bias) {
        auto gb_chunk = linear::BackwardBias(ch, c_i);
        auto gb_slice = grad_bias->Narrow(0, feat_off, c_i);
        gb_slice->CopyFrom(*gb_chunk);
      }

      feat_off += c_i;
    }

    if (const auto &ref = grad_input ? grad_input : grad_weight) {
      FeedbackManager::Instance().RecordZeroCopyView(
          "SplitLinearBackward(Fused)", dev_type, *ref);
    }
  }

  std::vector<std::shared_ptr<Tensor>> grad_inputs;
  if (bias_) {
    grad_inputs = {grad_input, grad_weight, grad_bias};
  } else {
    grad_inputs = {grad_input, grad_weight};
  }
  DispatchGradInputs(grad_inputs);
}

std::vector<std::shared_ptr<Tensor>> Linear::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Linear::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];
  bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  bool need_grad_bias =
      bias_ && ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  // Promote grad_output once when both dgrad and wgrad share the same
  // compute dtype (e.g., FP32 grad_output with BF16 weight/input under
  // autocast), eliminating duplicate full-tensor FP32->BF16 casts.
  std::shared_ptr<Tensor> grad_output_for_gemm = grad_output;
  if (need_grad_input && need_grad_weight && weight && input &&
      weight->Dtype() == input->Dtype() &&
      grad_output->Dtype() != weight->Dtype() &&
      grad_output->GetDevice().type() != Device::DeviceType::kCPU) {
    grad_output_for_gemm =
        std::make_shared<Tensor>(grad_output->To(weight->Dtype()));
  }

  if (need_grad_input) {
    grad_input = linear::BackwardInput(weight, grad_output_for_gemm,
                                       /*transpose=*/true, in_features_,
                                       out_features_, input_dims_);
  }
  if (need_grad_weight) {
    grad_weight =
        linear::BackwardWeight(input, grad_output_for_gemm,
                               /*transpose=*/true, in_features_, out_features_);
  }
  if (need_grad_bias) {
    grad_bias = linear::BackwardBias(grad_output, out_features_);
  }

  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  } else {
    return {grad_input, grad_weight};
  }
}
}  // namespace infini_train::autograd
