#include "infini_train/include/autograd/linear.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <typeinfo>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/gemm_planner.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/cuda_options.h"

namespace infini_train::autograd {
namespace {

bool ReuseGradientCast() {
  static const bool enabled = ReadCudaOption("INFINITRAIN_CUDA_REUSE_CAST");
  return enabled && IsStridedViewMode();
}

bool ShareDenseGradient(Device device) {
  if (device.IsCUDA()) {
    return ReuseGradientCast();
  }
  if (!device.IsPrivateUse1() || !IsStridedViewMode()) {
    return false;
  }
  // The MACA provider casts FP32 dOutput to the operand type independently
  // inside both dense backward kernels. Other providers may keep FP32.
  static const bool enabled = [] {
    const char *flag = std::getenv("INFINITRAIN_MACA_REUSE_CAST");
    return flag && std::string_view(flag) == "1" &&
           core::GetPrivateUse1BackendName() == "maca";
  }();
  return enabled;
}

bool IsGemmDtype(DataType dtype) {
  return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16;
}

// Views an N-D tensor (N >= 2) as [rows, last_dim] without copying when the
// leading dimensions can be collapsed into a single uniformly strided axis.
std::shared_ptr<Tensor> CollapseTo2DView(const std::shared_ptr<Tensor> &tensor,
                                         int64_t rows, int64_t cols) {
  if (tensor->Dims().size() == 2) {
    CHECK_EQ(tensor->Dims()[0], rows);
    CHECK_EQ(tensor->Dims()[1], cols);
    return tensor;
  }
  const std::vector<int64_t> target{rows, cols};
  auto strides =
      layout::ComputeViewStrides(tensor->Dims(), tensor->Strides(), target);
  if (!strides.has_value()) {
    return nullptr;
  }
  return tensor->AsStridedInternal(target, *strides, tensor->StorageOffset());
}

std::shared_ptr<Tensor> Transpose2DView(const std::shared_ptr<Tensor> &tensor) {
  CHECK_EQ(tensor->Dims().size(), 2);
  return tensor->AsStridedInternal({tensor->Dims()[1], tensor->Dims()[0]},
                                   {tensor->Strides()[1], tensor->Strides()[0]},
                                   tensor->StorageOffset());
}

int64_t LeadingBatchRows(const std::vector<int64_t> &dims) {
  return std::accumulate(dims.begin(), dims.end() - 1, int64_t{1},
                         std::multiplies<int64_t>{});
}

std::shared_ptr<Tensor> Zeros(const std::vector<int64_t> &dims, DataType dtype,
                              Device device) {
  auto result = std::make_shared<Tensor>(dims, dtype, device);
  if (result->NumElements() != 0) {
    result->Fill(0.f);
  }
  return result;
}

// Initialize GEMM's destination directly. Repeating one row avoids both a
// rank-dependent broadcast and the span-copy fallback for zero strides.
std::shared_ptr<Tensor> BroadcastBias(const std::shared_ptr<Tensor> &bias,
                                      int64_t rows) {
  auto row = bias->AsStridedInternal(
      {1, bias->Dims()[0]}, {0, bias->Strides()[0]}, bias->StorageOffset());
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {bias->GetDevice().type(), "RepeatInterleaveForward"}, row, rows,
      int64_t{0});
}

}  // namespace

namespace linear {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                bool transpose,
                                const std::shared_ptr<Tensor> &bias) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "LinearForward"}, input, weight, transpose,
      bias);
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardInput"}, weight,
      grad_output, transpose, in_features, out_features, input_dims);
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardWeight"}, input,
      grad_output, transpose, in_features, out_features);
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_features) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "LinearBackwardBias"}, grad_output,
      out_features);
}
}  // namespace linear

std::vector<std::shared_ptr<Tensor>> Linear::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto bias = input_tensors.size() == 3 ? input_tensors[2] : nullptr;
  CHECK(input && weight);
  CHECK_GE(input->Dims().size(), 2);
  CHECK_EQ(weight->Dims().size(), 2);
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  const int64_t in_features = weight->Dims()[1];
  const int64_t out_features = weight->Dims()[0];
  CHECK_EQ(input->Dims().back(), in_features);
  CHECK(weight->GetDevice() == device && weight->Dtype() == dtype);
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], out_features);
    CHECK(bias->GetDevice() == device && bias->Dtype() == dtype);
  }

  const bool try_gemm =
      IsStridedViewMode() &&
      (!input->IsContiguous() || !weight->IsContiguous()) &&
      IsGemmDtype(dtype) &&
      Dispatcher::Instance().HasKernel({device.type(), "Gemm"});
  if (!try_gemm && input->NumElements() != 0 && out_features != 0) {
    return {linear::Forward(input, weight, /*transpose=*/true, bias)};
  }

  const int64_t bs = LeadingBatchRows(input->Dims());
  auto output_dims = input->Dims();
  output_dims.back() = out_features;
  if (bs == 0 || out_features == 0) {
    return {std::make_shared<Tensor>(output_dims, dtype, device)};
  }
  auto restore_shape = [&](const std::shared_ptr<Tensor> &output) {
    return output->AsStridedInternal(output_dims,
                                     layout::ContiguousStrides(output_dims),
                                     output->StorageOffset());
  };
  if (in_features == 0) {
    return {bias ? restore_shape(BroadcastBias(bias, bs))
                 : Zeros(output_dims, dtype, device)};
  }

  if (auto input_2d = CollapseTo2DView(input, bs, in_features)) {
    auto output_2d =
        bias ? BroadcastBias(bias, bs)
             : std::make_shared<Tensor>(std::vector<int64_t>{bs, out_features},
                                        dtype, device);
    auto weight_t = Transpose2DView(weight);
    // Include bias in the FP32 accumulator before rounding to BF16.
    if (layout::ExecuteGemm(*input_2d, *weight_t, *output_2d, 1.f,
                            bias ? 1.f : 0.f)) {
      return {restore_shape(output_2d)};
    }
  }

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
}

bool Linear::CanFuseBfloat16Cast(const Function *destination) {
  if (!destination || typeid(*destination) != typeid(Linear)) {
    return false;
  }
  const auto *projection = static_cast<const Linear *>(destination);
  const auto &ac = projection->ctx_.forward_autocast_context();
  // Both dInput and dWeight cast dOutput to the GEMM input dtype. A bias
  // gradient instead needs the original FP32 dOutput for its reduction.
  return !projection->bias_ && ac.enabled &&
         ((ac.device_type == Device::DeviceType::kCUDA &&
           ReuseGradientCast()) ||
          (ac.device_type == Device::DeviceType::kPrivateUse1 &&
           IsStridedViewMode() &&
           core::GetPrivateUse1BackendName() == "maca")) &&
         ac.autocast_dtype == DataType::kBFLOAT16;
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

  const auto device = grad_output->GetDevice();
  const auto bs = LeadingBatchRows(input_dims_);
  CHECK_EQ(grad_output->Dims().size(), input_dims_.size());
  CHECK_EQ(grad_output->Dims().back(), out_features_);
  CHECK(std::equal(input_dims_.begin(), input_dims_.end() - 1,
                   grad_output->Dims().begin()));
  const auto &operand = input ? input : weight;
  const auto compute_dtype = operand ? operand->Dtype() : grad_output->Dtype();
  const auto output_dtype =
      compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;
  auto cast_grad = [&](DataType dtype) {
    if (grad_output->Dtype() == dtype) {
      return grad_output;
    }
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Cast"}, grad_output, dtype);
  };

  if (bs == 0 || in_features_ == 0 || out_features_ == 0) {
    if (need_grad_input) {
      grad_input = Zeros(input_dims_, output_dtype, device);
    }
    if (need_grad_weight) {
      grad_weight = Zeros({out_features_, in_features_}, output_dtype, device);
    }
    if (need_grad_bias) {
      if (bs == 0 || out_features_ == 0) {
        grad_bias = Zeros({out_features_}, output_dtype, device);
      } else {
        // A zero-width input still contributes one bias per output row.
        grad_bias =
            linear::BackwardBias(cast_grad(output_dtype), out_features_);
      }
    }
    if (bias_) {
      return {grad_input, grad_weight, grad_bias};
    }
    return {grad_input, grad_weight};
  }

  const bool try_gemm_input =
      need_grad_input && weight != nullptr &&
      (!weight->IsContiguous() || !grad_output->IsContiguous()) &&
      weight->GetDevice() == device && IsGemmDtype(weight->Dtype());
  const bool try_gemm_weight =
      need_grad_weight && input != nullptr &&
      (!input->IsContiguous() || !grad_output->IsContiguous()) &&
      input->GetDevice() == device && IsGemmDtype(input->Dtype());
  if ((try_gemm_input || try_gemm_weight) && IsStridedViewMode() &&
      Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    NoGradGuard guard;
    const auto go_2d =
        CollapseTo2DView(cast_grad(compute_dtype), bs, out_features_);
    if (go_2d && try_gemm_input) {
      auto candidate =
          std::make_shared<Tensor>(input_dims_, output_dtype, device);
      auto gi_2d = candidate->AsStridedInternal({bs, in_features_},
                                                {in_features_, 1}, 0);
      if (layout::ExecuteGemm(*go_2d, *weight, *gi_2d, 1.0f, 0.0f)) {
        grad_input = candidate;
      }
    }
    if (go_2d && try_gemm_weight) {
      auto in_2d = CollapseTo2DView(input, bs, in_features_);
      if (in_2d) {
        auto candidate = std::make_shared<Tensor>(
            std::vector<int64_t>{out_features_, in_features_}, output_dtype,
            device);
        auto go_2d_t = Transpose2DView(go_2d);
        if (layout::ExecuteGemm(*go_2d_t, *in_2d, *candidate, 1.0f, 0.0f)) {
          grad_weight = candidate;
        }
      }
    }
  }

  // The dense dInput and dWeight paths both convert dOutput to the
  // operand dtype. Share that conversion, leaving the FP32 dBias input
  // untouched. Release the temporary before any reduction workspace.
  auto gemm_grad = grad_output;
  if (need_grad_input && need_grad_weight && !grad_input && !grad_weight &&
      compute_dtype == DataType::kBFLOAT16 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      ShareDenseGradient(device)) {
    gemm_grad = cast_grad(compute_dtype);
  }
  if (need_grad_input && !grad_input) {
    grad_input =
        linear::BackwardInput(weight, gemm_grad, /*transpose=*/true,
                              in_features_, out_features_, input_dims_);
  }
  if (need_grad_weight && !grad_weight) {
    grad_weight = linear::BackwardWeight(input, gemm_grad, /*transpose=*/true,
                                         in_features_, out_features_);
  }
  gemm_grad.reset();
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
