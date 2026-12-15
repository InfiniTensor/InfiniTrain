#include "infini_train/include/autograd/matmul.h"

#include <numeric>
#include <optional>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/core/gemm_stride_helper.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::autograd {
namespace {
std::shared_ptr<Tensor> PrepareMatmulCpu(const std::shared_ptr<Tensor> &tensor,
                                         const char *op_name,
                                         const char *role) {
  if (tensor && !tensor->IsContiguous()) {
    FeedbackManager::Instance().RecordNativeStride(
        op_name, Device::DeviceType::kCPU, *tensor, role,
        "Native strided CPU matmul execution");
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

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  auto device_type = input1->GetDevice().type();
  if (device_type == Device::DeviceType::kCPU) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "MatmulForward"},
        PrepareMatmulCpu(input1, "MatmulForward", "input1"),
        PrepareMatmulCpu(input2, "MatmulForward", "input2"))};
  }
  const bool has_output_perm = !output_physical_perm_.empty();
  if ((!has_output_perm && input1->IsContiguous() && input2->IsContiguous()) ||
      !Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "MatmulForward"}, input1, input2)};
  }

  const auto &input_dims = input1->Dims();
  const auto &other_dims = input2->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());
  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];
  for (size_t i = 0; i + 2 < input_dims.size(); ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  const auto dtype = input1->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims.back() = n;
  std::shared_ptr<Tensor> output;
  if (has_output_perm) {
    const auto out_strides =
        core::ComputePermutedLayoutStrides(output_dims, output_physical_perm_);
    if (core::ShouldUseStridedGemmOutput(*input1, *input2, output_dims,
                                         out_strides, dtype)) {
      output = core::AllocateStridedGemmOutput(output_dims, out_strides, dtype,
                                               input1->GetDevice());
    }
  }
  if (!output) {
    output =
        std::make_shared<Tensor>(output_dims, dtype, input1->GetDevice());
  }
  core::ExecuteStridedMatmulGemm(input1, /*want_left_trans=*/false, input2,
                                 /*want_right_trans=*/false, output, m, n, k,
                                 dtype, dtype, "MatmulForward", "input1",
                                 "input2");
  return {output};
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
  input1_strides_ = input1->Strides();
  input2_strides_ = input2->Strides();
  out_features_ = output->Dims()[0];
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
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
  const bool has_gemm = Dispatcher::Instance().HasKernel({device, "Gemm"});

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;
  std::shared_ptr<Tensor> cached_g_prom = nullptr;
  std::optional<DataType> cached_g_dtype;
  auto promote_grad_once = [&](DataType target_dtype) {
    if (cached_g_prom && cached_g_dtype == target_dtype) {
      return cached_g_prom;
    }
    cached_g_prom = PromoteDtypeIfNeeded(grad_output, target_dtype);
    cached_g_dtype = target_dtype;
    return cached_g_prom;
  };

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    if (device == Device::DeviceType::kCPU) {
      grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardInput"},
          PrepareMatmulCpu(input2, "MatmulBackwardInput", "other"),
          PrepareMatmulCpu(grad_output, "MatmulBackwardInput", "grad_output"),
          input1_dims_);
    } else {
      const bool input1_is_permuted =
          has_gemm &&
          !TensorImpl::ComputeContiguous(input1_dims_, input1_strides_) &&
          core::IsCompactPermutedGemmOutputLayout(input1_dims_,
                                                  input1_strides_);
      if ((!input1_is_permuted && input2->IsContiguous() &&
           grad_output->IsContiguous()) ||
          !has_gemm) {
        grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MatmulBackwardInput"}, input2, grad_output, input1_dims_);
      } else {
        const auto &other_dims = input2->Dims();
        const auto &grad_dims = grad_output->Dims();
        CHECK_GE(other_dims.size(), 2);
        CHECK_EQ(other_dims.size(), grad_dims.size());
        const int64_t m = grad_dims[grad_dims.size() - 2];
        const int64_t k = other_dims[other_dims.size() - 2];
        const int64_t n = other_dims[other_dims.size() - 1];
        for (size_t i = 0; i + 2 < grad_dims.size(); ++i) {
          CHECK_EQ(grad_dims[i], other_dims[i]) << "Batch dims must match";
        }
        const auto compute_dtype = input2->Dtype();
        const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
        auto g_prom = promote_grad_once(compute_dtype);
        if (input1_is_permuted &&
            core::ShouldUseStridedGemmOutput(*g_prom, *input2, input1_dims_,
                                             input1_strides_, output_dtype)) {
          grad_input = core::AllocateStridedGemmOutput(
              input1_dims_, input1_strides_, output_dtype,
              grad_output->GetDevice());
        } else {
          grad_input = std::make_shared<Tensor>(input1_dims_, output_dtype,
                                                grad_output->GetDevice());
        }
        core::ExecuteStridedMatmulGemm(
            g_prom, /*want_left_trans=*/false, input2,
            /*want_right_trans=*/true, grad_input, m, k, n, compute_dtype,
            output_dtype, "MatmulBackwardInput", "grad_output", "other");
      }
    }
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    if (device == Device::DeviceType::kCPU) {
      grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardOther"},
          PrepareMatmulCpu(input1, "MatmulBackwardOther", "input1"),
          PrepareMatmulCpu(grad_output, "MatmulBackwardOther", "grad_output"),
          input2_dims_);
    } else {
      const bool input2_is_permuted =
          has_gemm &&
          !TensorImpl::ComputeContiguous(input2_dims_, input2_strides_) &&
          core::IsCompactPermutedGemmOutputLayout(input2_dims_,
                                                  input2_strides_);
      if ((!input2_is_permuted && input1->IsContiguous() &&
           grad_output->IsContiguous()) ||
          !has_gemm) {
        grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MatmulBackwardOther"}, input1, grad_output, input2_dims_);
      } else {
        const auto &in_dims = input1->Dims();
        const auto &grad_dims = grad_output->Dims();
        CHECK_GE(in_dims.size(), 2);
        CHECK_EQ(in_dims.size(), grad_dims.size());
        const int64_t m = in_dims[in_dims.size() - 2];
        const int64_t k = in_dims[in_dims.size() - 1];
        const int64_t n = grad_dims[grad_dims.size() - 1];
        CHECK_EQ(m, grad_dims[grad_dims.size() - 2]);
        CHECK_EQ(k, input2_dims_[input2_dims_.size() - 2]);
        for (size_t i = 0; i + 2 < in_dims.size(); ++i) {
          CHECK_EQ(in_dims[i], grad_dims[i]) << "Batch dims must match";
        }
        const auto compute_dtype = input1->Dtype();
        const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
        auto g_prom = promote_grad_once(compute_dtype);
        if (input2_is_permuted &&
            core::ShouldUseStridedGemmOutput(*input1, *g_prom, input2_dims_,
                                             input2_strides_, output_dtype)) {
          grad_other = core::AllocateStridedGemmOutput(
              input2_dims_, input2_strides_, output_dtype,
              grad_output->GetDevice());
        } else {
          grad_other = std::make_shared<Tensor>(input2_dims_, output_dtype,
                                                grad_output->GetDevice());
        }
        core::ExecuteStridedMatmulGemm(
            input1, /*want_left_trans=*/true, g_prom,
            /*want_right_trans=*/false, grad_other, k, n, m, compute_dtype,
            output_dtype, "MatmulBackwardOther", "input1", "grad_output");
      }
    }
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
