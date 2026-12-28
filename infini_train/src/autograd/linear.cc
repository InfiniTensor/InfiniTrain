#include "infini_train/include/autograd/linear.h"

#include <optional>
#include <ostream>
#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/generic_strided_gemm.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

std::shared_ptr<Tensor> GuardExternalBackend(
    const std::shared_ptr<Tensor> &tensor, const char *op_name) {
  if (!tensor) {
    return tensor;
  }
  const auto dev_type = tensor->GetDevice().type();
  if (dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    return tensor->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  }
  if (!tensor->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit(op_name);
  }
  return tensor;
}

}  // namespace

namespace linear {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                bool transpose,
                                const std::shared_ptr<Tensor> &bias) {
  const auto dev_type = input->GetDevice().type();
  const bool any_non_contig = !input->IsContiguous() ||
                              !weight->IsContiguous() ||
                              (bias && !bias->IsContiguous());
  if (any_non_contig && dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    if (auto out =
            TryGenericStridedLinearForward(input, weight, transpose, bias)) {
      return out;
    }
  }
  auto safe_input = GuardExternalBackend(input, "LinearForward");
  auto safe_weight = GuardExternalBackend(weight, "LinearForward");
  auto safe_bias = GuardExternalBackend(bias, "LinearForward");
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {safe_input->GetDevice().type(), "LinearForward"}, safe_input,
      safe_weight, transpose, safe_bias);
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  const auto dev_type = grad_output->GetDevice().type();
  if ((!weight->IsContiguous() || !grad_output->IsContiguous()) &&
      dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    if (auto out = TryGenericStridedLinearBackwardInput(
            weight, grad_output, transpose, in_features, out_features,
            input_dims)) {
      return out;
    }
  }
  auto safe_weight = GuardExternalBackend(weight, "LinearBackwardInput");
  auto safe_grad_output =
      GuardExternalBackend(grad_output, "LinearBackwardInput");
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {safe_grad_output->GetDevice().type(), "LinearBackwardInput"},
      safe_weight, safe_grad_output, transpose, in_features, out_features,
      input_dims);
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto dev_type = grad_output->GetDevice().type();
  if ((!input->IsContiguous() || !grad_output->IsContiguous()) &&
      dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    if (auto out = TryGenericStridedLinearBackwardWeight(
            input, grad_output, transpose, in_features, out_features)) {
      return out;
    }
  }
  auto safe_input = GuardExternalBackend(input, "LinearBackwardWeight");
  auto safe_grad_output =
      GuardExternalBackend(grad_output, "LinearBackwardWeight");
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {safe_grad_output->GetDevice().type(), "LinearBackwardWeight"},
      safe_input, safe_grad_output, transpose, in_features, out_features);
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_features) {
  auto safe_grad_output =
      GuardExternalBackend(grad_output, "LinearBackwardBias");
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {safe_grad_output->GetDevice().type(), "LinearBackwardBias"},
      safe_grad_output, out_features);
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

  grad_output_cast_dtype_.reset();
  const bool need_bias =
      bias_ && ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];
  if ((need_input || need_weight) &&
      input->GetDevice().type() == Device::DeviceType::kCUDA &&
      weight->GetDevice().type() == Device::DeviceType::kCUDA &&
      (!need_bias ||
       input_tensors[2]->GetDevice().type() == Device::DeviceType::kCUDA)) {
    std::optional<DataType> target_dtype;
    bool compatible = true;
    auto consider = [&](const std::shared_ptr<Tensor> &t) {
      const DataType dt = t->Dtype();
      if (dt != DataType::kBFLOAT16 && dt != DataType::kFLOAT16) {
        compatible = false;
        return;
      }
      if (target_dtype.has_value() && *target_dtype != dt) {
        compatible = false;
        return;
      }
      target_dtype = dt;
    };
    if (need_input) {
      consider(weight);
    }
    if (need_weight) {
      consider(input);
    }
    if (need_bias) {
      consider(input_tensors[2]);
    }
    if (compatible && target_dtype.has_value()) {
      grad_output_cast_dtype_ = target_dtype;
    }
  }
}

std::optional<DataType> Linear::RequiredGradOutputDtype(int output_idx,
                                                        int /*depth*/) const {
  if (output_idx != 0 || StrideFeedback::Instance().PureViewOnly()) {
    return std::nullopt;
  }
  return grad_output_cast_dtype_;
}

std::vector<std::shared_ptr<Tensor>> Linear::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::vector<std::shared_ptr<Tensor>> Linear::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}

std::vector<std::shared_ptr<Tensor>> Linear::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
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

  const auto device = grad_output->GetDevice().type();
  const bool pure_view_only = StrideFeedback::Instance().PureViewOnly();
  std::shared_ptr<Tensor> grad_output_gemm = grad_output;
  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  std::optional<DataType> target_cast_dtype;
  if (!pure_view_only && device == Device::DeviceType::kCUDA &&
      need_grad_bias && (need_grad_input || need_grad_weight) &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    bool compatible = true;
    auto consider = [&](const std::shared_ptr<Tensor> &t) {
      if (!t) {
        compatible = false;
        return;
      }
      const DataType dt = t->Dtype();
      if (dt != DataType::kBFLOAT16 && dt != DataType::kFLOAT16) {
        compatible = false;
        return;
      }
      if (target_cast_dtype.has_value() && *target_cast_dtype != dt) {
        compatible = false;
        return;
      }
      target_cast_dtype = dt;
    };
    if (need_grad_input) {
      consider(weight);
    }
    if (need_grad_weight) {
      consider(input);
    }
    if (!compatible) {
      target_cast_dtype.reset();
    }
  }

  if (target_cast_dtype.has_value()) {
    if (!grad_output->IsContiguous()) {
      StrideFeedback::Instance().RecordZeroCopyHit("LinearBackwardCastAndBias");
    }
    std::tie(grad_output_gemm, grad_bias) =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "LinearBackwardCastAndBias"}, grad_output,
                out_features_, *target_cast_dtype);
  } else if (device == Device::DeviceType::kCUDA && need_grad_input &&
             need_grad_weight && input && weight &&
             input->Dtype() == weight->Dtype() &&
             grad_output->Dtype() != weight->Dtype()) {
    // Convert once instead of letting LinearBackwardInput and
    // LinearBackwardWeight each independently cast grad_output.
    grad_output_gemm =
        std::make_shared<Tensor>(grad_output->To(weight->Dtype()));
  }

  if (need_grad_input) {
    if (!pure_view_only && use_engine_hints &&
        device == Device::DeviceType::kCUDA && weight &&
        weight->Dtype() == DataType::kBFLOAT16) {
      const auto consumer_dtype = ConsumerGradInputDtype(0);
      if (consumer_dtype.has_value() &&
          *consumer_dtype == DataType::kBFLOAT16 &&
          Dispatcher::Instance().HasKernel(
              {device, "LinearBackwardInputWithDtype"})) {
        auto safe_weight = GuardExternalBackend(weight, "LinearBackwardInput");
        auto safe_grad_output =
            GuardExternalBackend(grad_output_gemm, "LinearBackwardInput");
        const DataType out_dtype = *consumer_dtype;
        grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "LinearBackwardInputWithDtype"}, safe_weight,
            safe_grad_output, /*transpose=*/true, in_features_, out_features_,
            input_dims_, out_dtype);
      }
    }
    if (!grad_input) {
      grad_input =
          linear::BackwardInput(weight, grad_output_gemm, /*transpose=*/true,
                                in_features_, out_features_, input_dims_);
    }
  }
  if (need_grad_weight) {
    grad_weight =
        linear::BackwardWeight(input, grad_output_gemm, /*transpose=*/true,
                               in_features_, out_features_);
  }
  grad_output_gemm.reset();
  if (need_grad_bias && !grad_bias) {
    grad_bias = linear::BackwardBias(grad_output, out_features_);
  }

  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  } else {
    return {grad_input, grad_weight};
  }
}
}  // namespace infini_train::autograd
