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

namespace infini_train::autograd {
namespace {
std::shared_ptr<Tensor> PrepareMatmulCpu(
    const std::shared_ptr<Tensor> &tensor, const char *op_name,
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
  if ((input1->IsContiguous() && input2->IsContiguous()) ||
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

  core::GemmMatrixLayout layout1, layout2;
  auto prep1 = core::PrepareGemmOperand(input1, /*allow_batched=*/true, 0,
                                        "MatmulForward", "input1", &layout1);
  auto prep2 = core::PrepareGemmOperand(input2, /*allow_batched=*/true, 0,
                                        "MatmulForward", "input2", &layout2);

  std::vector<int64_t> output_dims = input_dims;
  output_dims.back() = n;
  const auto dtype = prep1->Dtype();
  auto output = std::make_shared<Tensor>(output_dims, dtype, prep1->GetDevice());
  Dispatcher::Instance().Call<void>(
      {device_type, "Gemm"}, prep1->GetDevice(),
      core::BuildColMajorGemmParams(
          prep1->DataPtr(), layout1, /*want_left_trans=*/false,
          prep2->DataPtr(), layout2, /*want_right_trans=*/false,
          output->DataPtr(), m, n, k, dtype, dtype));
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
    } else if ((input2->IsContiguous() && grad_output->IsContiguous()) ||
               !Dispatcher::Instance().HasKernel({device, "Gemm"})) {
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
      core::GemmMatrixLayout g_layout, other_layout;
      auto prep_g = core::PrepareGemmOperand(g_prom, /*allow_batched=*/true, 0,
                                             "MatmulBackwardInput",
                                             "grad_output", &g_layout);
      auto prep_other = core::PrepareGemmOperand(
          input2, /*allow_batched=*/true, 0, "MatmulBackwardInput", "other",
          &other_layout);
      grad_input = std::make_shared<Tensor>(input1_dims_, output_dtype,
                                            grad_output->GetDevice());
      Dispatcher::Instance().Call<void>(
          {device, "Gemm"}, grad_output->GetDevice(),
          core::BuildColMajorGemmParams(
              prep_g->DataPtr(), g_layout, /*want_left_trans=*/false,
              prep_other->DataPtr(), other_layout, /*want_right_trans=*/true,
              grad_input->DataPtr(), m, k, n, compute_dtype, output_dtype));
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
    } else if ((input1->IsContiguous() && grad_output->IsContiguous()) ||
               !Dispatcher::Instance().HasKernel({device, "Gemm"})) {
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
      core::GemmMatrixLayout in_layout, g_layout;
      auto prep_in = core::PrepareGemmOperand(
          input1, /*allow_batched=*/true, 0, "MatmulBackwardOther", "input1",
          &in_layout);
      auto prep_g = core::PrepareGemmOperand(
          g_prom, /*allow_batched=*/true, 0, "MatmulBackwardOther",
          "grad_output", &g_layout);
      grad_other = std::make_shared<Tensor>(input2_dims_, output_dtype,
                                            grad_output->GetDevice());
      Dispatcher::Instance().Call<void>(
          {device, "Gemm"}, grad_output->GetDevice(),
          core::BuildColMajorGemmParams(
              prep_in->DataPtr(), in_layout, /*want_left_trans=*/true,
              prep_g->DataPtr(), g_layout, /*want_right_trans=*/false,
              grad_other->DataPtr(), k, n, m, compute_dtype, output_dtype));
    }
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
