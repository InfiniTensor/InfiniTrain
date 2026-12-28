#include "infini_train/include/autograd/matmul.h"

#include <stddef.h>

#include <algorithm>
#include <limits>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/generic_strided_gemm.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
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

bool IsRowStackableBatchDim(const std::shared_ptr<Tensor> &tensor,
                            size_t batch_dim_idx) {
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t ndim = dims.size();
  const int64_t m = dims[ndim - 2];
  const int64_t n = dims[ndim - 1];
  const auto layout =
      InspectBlasMatrixLayout(m, n, strides[ndim - 2], strides[ndim - 1]);
  if (!layout.supported || !layout.is_row_major) {
    return false;
  }
  const int64_t s = strides[batch_dim_idx];
  if (m == 1) {
    return s >= std::max<int64_t>(n, 1) && s <= std::numeric_limits<int>::max();
  }
  return s == m * layout.ld;
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto dev_type = input_tensors[0]->GetDevice().type();
  if ((!input_tensors[0]->IsContiguous() ||
       !input_tensors[1]->IsContiguous()) &&
      dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    if (auto out = TryGenericStridedMatmulForward(input_tensors[0],
                                                  input_tensors[1])) {
      return {out};
    }
  }
  auto input1 = GuardExternalBackend(input_tensors[0], "MatmulForward");
  auto input2 = GuardExternalBackend(input_tensors[1], "MatmulForward");

  auto device = input1->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MatmulForward"}, input1, input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];
  const auto &output = output_tensors[0];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = grad_output^T @ input1, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward({need_grad_input2 ? input1 : nullptr,
                        need_grad_input1 ? input2 : nullptr});
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
  out_features_ = output->Dims()[0];

  grad_output_cast_dtype_.reset();
  if ((need_grad_input1 || need_grad_input2) &&
      input1->GetDevice().type() == Device::DeviceType::kCUDA &&
      input2->GetDevice().type() == Device::DeviceType::kCUDA) {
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
    if (need_grad_input1) {
      consider(input2);
    }
    if (need_grad_input2) {
      consider(input1);
    }
    if (compatible && target_dtype.has_value()) {
      grad_output_cast_dtype_ = target_dtype;
    }
  }
}

std::optional<DataType> Matmul::RequiredGradOutputDtype(int output_idx,
                                                        int /*depth*/) const {
  if (output_idx != 0 || StrideFeedback::Instance().PureViewOnly()) {
    return std::nullopt;
  }
  return grad_output_cast_dtype_;
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/false);
}

std::vector<std::shared_ptr<Tensor>> Matmul::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, /*use_engine_hints=*/true);
}

std::vector<std::shared_ptr<Tensor>> Matmul::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    bool use_engine_hints) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  auto device = grad_output->GetDevice().type();
  const bool pure_view_only = StrideFeedback::Instance().PureViewOnly();

  std::optional<std::vector<int64_t>> target_other_dims;
  const bool allow_reduced_other = input1 != nullptr && input2 != nullptr &&
                                   (input1->Dtype() == DataType::kBFLOAT16 ||
                                    input1->Dtype() == DataType::kFLOAT16) &&
                                   (input2->Dtype() == DataType::kBFLOAT16 ||
                                    input2->Dtype() == DataType::kFLOAT16);
  if (!pure_view_only && use_engine_hints && need_grad_input2 &&
      allow_reduced_other && device == Device::DeviceType::kCUDA &&
      input2_dims_.size() >= 3 &&
      Dispatcher::Instance().HasKernel(
          {device, "MatmulBackwardOtherReduced"})) {
    if (auto reduced = ConsumerGradInputReducedDims(1);
        reduced.has_value() && reduced->size() == input2_dims_.size()) {
      const size_t batch_ndim = input2_dims_.size() - 2;
      bool valid = true;
      bool has_reduction = false;
      std::vector<int64_t> candidate = input2_dims_;
      for (size_t d = 0; d < batch_ndim; ++d) {
        const int64_t r = (*reduced)[d];
        if (r != 1 && r != input2_dims_[d]) {
          valid = false;
          break;
        }
        if (r == 1 && input2_dims_[d] > 1) {
          candidate[d] = 1;
          has_reduction = true;
        }
      }
      if (valid && has_reduction) {
        target_other_dims = std::move(candidate);
      }
    }
  }

  std::shared_ptr<Tensor> grad_output_gemm = grad_output;
  if (device == Device::DeviceType::kCUDA && need_grad_input1 &&
      need_grad_input2 && input1 && input2 &&
      input1->Dtype() == input2->Dtype()) {
    if (grad_output->Dtype() != input1->Dtype()) {
      // Convert once instead of letting MatmulBackwardInput and
      // MatmulBackwardOther each independently cast grad_output.
      grad_output_gemm =
          std::make_shared<Tensor>(grad_output->To(input1->Dtype()));
    } else if (!grad_output->IsContiguous() &&
               grad_output->Dims().size() >= 3) {
      // When grad_output arrives already in compute dtype (e.g. cast-sunk BF16)
      // with a non-row-stackable trailing batch dim that either broadcast-M
      // folding or Expand-K reduction can fold, materialize once so both GEMMs
      // stay on the folded strided-batched path.
      const auto &go_dims = grad_output->Dims();
      int64_t last_batch = static_cast<int64_t>(go_dims.size()) - 3;
      while (last_batch >= 0 && go_dims[static_cast<size_t>(last_batch)] == 1) {
        --last_batch;
      }
      if (last_batch >= 0) {
        const size_t d = static_cast<size_t>(last_batch);
        const bool want_bcast_fold = input2->Strides()[d] == 0;
        const bool want_reduce_fold =
            target_other_dims.has_value() && (*target_other_dims)[d] == 1;
        if ((want_bcast_fold || want_reduce_fold) &&
            !IsRowStackableBatchDim(grad_output, d)) {
          grad_output_gemm = grad_output->Contiguous();
        }
      }
    }
  }

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    if ((!input2->IsContiguous() || !grad_output_gemm->IsContiguous()) &&
        device != Device::DeviceType::kCPU &&
        device != Device::DeviceType::kCUDA) {
      grad_input = TryGenericStridedMatmulBackwardInput(
          input2, grad_output_gemm, input1_dims_);
    }
    if (!grad_input) {
      auto safe_input2 = GuardExternalBackend(input2, "MatmulBackwardInput");
      auto safe_grad_output =
          GuardExternalBackend(grad_output_gemm, "MatmulBackwardInput");
      auto &disp = Dispatcher::Instance();
      if (!pure_view_only && use_engine_hints &&
          device == Device::DeviceType::kCUDA &&
          safe_input2->Dtype() == DataType::kBFLOAT16) {
        const auto consumer_dtype = ConsumerGradInputDtype(0);
        if (consumer_dtype.has_value() &&
            *consumer_dtype == DataType::kBFLOAT16 &&
            disp.HasKernel({device, "MatmulBackwardInputWithDtype"})) {
          const DataType out_dtype = *consumer_dtype;
          grad_input = disp.Call<std::shared_ptr<Tensor>>(
              {device, "MatmulBackwardInputWithDtype"}, safe_input2,
              safe_grad_output, input1_dims_, out_dtype);
        }
      }
      if (!grad_input) {
        grad_input = disp.Call<std::shared_ptr<Tensor>>(
            {device, "MatmulBackwardInput"}, safe_input2, safe_grad_output,
            input1_dims_);
      }
    }
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    if ((!input1->IsContiguous() || !grad_output_gemm->IsContiguous()) &&
        device != Device::DeviceType::kCPU &&
        device != Device::DeviceType::kCUDA) {
      grad_other = TryGenericStridedMatmulBackwardOther(
          input1, grad_output_gemm, input2_dims_);
    }
    if (!grad_other) {
      auto safe_input1 = GuardExternalBackend(input1, "MatmulBackwardOther");
      auto safe_grad_output =
          GuardExternalBackend(grad_output_gemm, "MatmulBackwardOther");
      auto &disp = Dispatcher::Instance();
      if (!pure_view_only && use_engine_hints &&
          device == Device::DeviceType::kCUDA &&
          safe_input1->Dtype() == DataType::kBFLOAT16) {
        const auto consumer_dtype = ConsumerGradInputDtype(1);
        if (consumer_dtype.has_value() &&
            *consumer_dtype == DataType::kBFLOAT16) {
          const DataType out_dtype = *consumer_dtype;
          if (target_other_dims.has_value() &&
              disp.HasKernel({device, "MatmulBackwardOtherReducedWithDtype"})) {
            grad_other = disp.Call<std::shared_ptr<Tensor>>(
                {device, "MatmulBackwardOtherReducedWithDtype"}, safe_input1,
                safe_grad_output, *target_other_dims, out_dtype);
          } else if (!target_other_dims.has_value() &&
                     disp.HasKernel({device, "MatmulBackwardOtherWithDtype"})) {
            grad_other = disp.Call<std::shared_ptr<Tensor>>(
                {device, "MatmulBackwardOtherWithDtype"}, safe_input1,
                safe_grad_output, input2_dims_, out_dtype);
          }
        }
      }
      if (!grad_other) {
        if (target_other_dims.has_value()) {
          grad_other = disp.Call<std::shared_ptr<Tensor>>(
              {device, "MatmulBackwardOtherReduced"}, safe_input1,
              safe_grad_output, *target_other_dims);
        } else {
          grad_other = disp.Call<std::shared_ptr<Tensor>>(
              {device, "MatmulBackwardOther"}, safe_input1, safe_grad_output,
              input2_dims_);
        }
      }
    }
  }
  grad_output_gemm.reset();

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
