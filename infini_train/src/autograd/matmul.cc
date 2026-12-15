#include "infini_train/include/autograd/matmul.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <ostream>
#include <vector>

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

// Creates a zero-copy view of `t` with batch dims [0..ndim-3] broadcast to
// `target_batch_dims` (setting stride = 0 on size-1 expanded axes).
std::shared_ptr<Tensor> BroadcastBatchDimsZeroCopy(
    const std::shared_ptr<Tensor> &t,
    const std::vector<int64_t> &target_batch_dims) {
  const auto &dims = t->Dims();
  const size_t ndim = dims.size();
  CHECK_GE(ndim, 2);
  CHECK_EQ(target_batch_dims.size() + 2, ndim);
  bool needs_bcast = false;
  std::vector<int64_t> new_dims = dims;
  std::vector<int64_t> new_strides = t->Strides();
  for (size_t i = 0; i + 2 < ndim; ++i) {
    if (dims[i] != target_batch_dims[i]) {
      CHECK_EQ(dims[i], 1) << "Matmul batch dims must match or be 1";
      new_dims[i] = target_batch_dims[i];
      new_strides[i] = 0;
      needs_bcast = true;
    }
  }
  if (!needs_bcast) {
    return t;
  }
  return std::make_shared<Tensor>(t->Storage(), t->StorageOffset(),
                                  std::move(new_dims), std::move(new_strides),
                                  t->Dtype());
}

std::shared_ptr<Tensor> ReduceBroadcastBatchDimsCpu(
    std::shared_ptr<Tensor> grad, const std::vector<int64_t> &target_dims) {
  CHECK_EQ(grad->Dims().size(), target_dims.size());
  for (size_t i = 0; i + 2 < target_dims.size(); ++i) {
    if (target_dims[i] == 1 && grad->Dims()[i] > 1) {
      grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {grad->GetDevice().type(), "SumForward"}, grad,
          static_cast<int64_t>(i), true);
    }
  }
  return grad;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  const auto &input_dims = input1->Dims();
  const auto &other_dims = input2->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());
  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  bool has_batch_broadcast = false;
  std::vector<int64_t> batch_dims(input_dims.size() - 2);
  for (size_t i = 0; i + 2 < input_dims.size(); ++i) {
    if (input_dims[i] == other_dims[i]) {
      batch_dims[i] = input_dims[i];
    } else if (input_dims[i] == 1) {
      batch_dims[i] = other_dims[i];
      has_batch_broadcast = true;
    } else if (other_dims[i] == 1) {
      batch_dims[i] = input_dims[i];
      has_batch_broadcast = true;
    } else {
      LOG(FATAL) << "Matmul batch dims must match or be 1 at axis " << i
                 << ": got " << input_dims[i] << " vs " << other_dims[i];
    }
  }

  auto b_in1 = has_batch_broadcast
                   ? BroadcastBatchDimsZeroCopy(input1, batch_dims)
                   : input1;
  auto b_in2 = has_batch_broadcast
                   ? BroadcastBatchDimsZeroCopy(input2, batch_dims)
                   : input2;

  auto device_type = input1->GetDevice().type();
  if (device_type == Device::DeviceType::kCPU) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "MatmulForward"},
        PrepareMatmulCpu(b_in1, "MatmulForward", "input1"),
        PrepareMatmulCpu(b_in2, "MatmulForward", "input2"))};
  }
  const bool has_output_perm = !output_physical_perm_.empty();
  if ((!has_output_perm && !has_batch_broadcast && input1->IsContiguous() &&
       input2->IsContiguous()) ||
      !Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "MatmulForward"}, b_in1, b_in2)};
  }

  const auto dtype = input1->Dtype();
  std::vector<int64_t> output_dims = batch_dims;
  output_dims.push_back(m);
  output_dims.push_back(n);

  std::shared_ptr<Tensor> output;
  if (has_output_perm) {
    const auto out_strides =
        core::ComputePermutedLayoutStrides(output_dims, output_physical_perm_);
    if (core::ShouldUseStridedGemmOutput(*b_in1, *b_in2, output_dims,
                                         out_strides, dtype)) {
      output = core::AllocateStridedGemmOutput(output_dims, out_strides, dtype,
                                               input1->GetDevice());
    }
  }
  if (!output) {
    output =
        std::make_shared<Tensor>(output_dims, dtype, input1->GetDevice());
  }
  core::ExecuteStridedMatmulGemm(b_in1, /*want_left_trans=*/false, b_in2,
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

  auto try_claim_dest = [&](const std::shared_ptr<Tensor> &t,
                            const std::vector<int64_t> &dims,
                            bool need_grad) -> std::shared_ptr<GradDestinationHint> {
    const auto &hint = t ? t->grad_dest_hint() : nullptr;
    if (!need_grad || !hint || !hint->shared_dest ||
        t->GetDevice().type() == Device::DeviceType::kCPU) {
      return nullptr;
    }
    bool valid_gemm_out = (hint->dims == dims && dims.size() >= 2 &&
                           hint->strides.size() == dims.size());
    if (valid_gemm_out) {
      const size_t nd = dims.size();
      const int64_t rows = dims[nd - 2];
      const int64_t cols = dims[nd - 1];
      const int64_t s_row = hint->strides[nd - 2];
      const int64_t s_col = hint->strides[nd - 1];
      const bool row_major_ok =
          (cols <= 1 || s_col == 1) && (rows <= 1 || s_row >= cols);
      const bool col_major_ok =
          (rows <= 1 || s_row == 1) && (cols <= 1 || s_col >= rows);
      valid_gemm_out = row_major_ok || col_major_ok;
      for (size_t b = 0; valid_gemm_out && b + 2 < nd; ++b) {
        if (dims[b] > 1 && hint->strides[b] <= 0) {
          valid_gemm_out = false;
        }
      }
    }
    if (valid_gemm_out && hint->shared_dest->ClaimChunk(hint->chunk_idx)) {
      return hint;
    }
    hint->shared_dest->valid = false;
    return nullptr;
  };
  input1_dest_hint_ = try_claim_dest(input1, input1_dims_, need_grad_input1);
  input2_dest_hint_ = try_claim_dest(input2, input2_dims_, need_grad_input2);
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
  const auto &grad_dims = grad_output->Dims();
  std::vector<int64_t> grad_batch_dims(grad_dims.begin(), grad_dims.end() - 2);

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
    auto b_in2 = BroadcastBatchDimsZeroCopy(input2, grad_batch_dims);
    bool input1_needs_reduce = false;
    for (size_t i = 0; i + 2 < grad_dims.size(); ++i) {
      if (input1_dims_[i] != grad_dims[i]) {
        CHECK_EQ(input1_dims_[i], 1);
        input1_needs_reduce = true;
      }
    }
    if (device == Device::DeviceType::kCPU) {
      std::vector<int64_t> full_in1_dims = grad_batch_dims;
      full_in1_dims.push_back(input1_dims_[input1_dims_.size() - 2]);
      full_in1_dims.push_back(input1_dims_[input1_dims_.size() - 1]);
      grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardInput"},
          PrepareMatmulCpu(b_in2, "MatmulBackwardInput", "other"),
          PrepareMatmulCpu(grad_output, "MatmulBackwardInput", "grad_output"),
          full_in1_dims);
      if (input1_needs_reduce) {
        grad_input = ReduceBroadcastBatchDimsCpu(grad_input, input1_dims_);
      }
    } else {
      const bool use_dest1 =
          has_gemm && input1_dest_hint_ && input1_dest_hint_->shared_dest &&
          input1_dest_hint_->shared_dest->AllChunksClaimed();
      const auto target_in1_strides =
          (!use_dest1 && has_gemm)
              ? core::ComputeCompactLayoutMatchingOrder(input1_dims_,
                                                        input1_strides_)
              : std::vector<int64_t>{};
      const bool input1_has_target_perm = !target_in1_strides.empty();
      if ((!use_dest1 && !input1_has_target_perm && !input1_needs_reduce &&
           b_in2->IsContiguous() && grad_output->IsContiguous()) ||
          !has_gemm) {
        grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MatmulBackwardInput"}, b_in2, grad_output, input1_dims_);
      } else {
        const auto &other_dims = b_in2->Dims();
        CHECK_GE(other_dims.size(), 2);
        CHECK_EQ(other_dims.size(), grad_dims.size());
        const int64_t m = grad_dims[grad_dims.size() - 2];
        const int64_t k = other_dims[other_dims.size() - 2];
        const int64_t n = other_dims[other_dims.size() - 1];
        const auto compute_dtype = input2->Dtype();
        const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
        auto g_prom = promote_grad_once(compute_dtype);
        if (use_dest1) {
          if (auto dest_buf =
                  input1_dest_hint_->shared_dest->EnsureBuffer(output_dtype)) {
            grad_input = std::make_shared<Tensor>(
                dest_buf->Storage(), input1_dest_hint_->storage_offset,
                input1_dims_, input1_dest_hint_->strides, output_dtype);
          }
        }
        if (!grad_input && input1_has_target_perm &&
            core::ShouldUseStridedGemmOutput(*g_prom, *b_in2, input1_dims_,
                                             target_in1_strides,
                                             output_dtype)) {
          grad_input = core::AllocateStridedGemmOutput(
              input1_dims_, target_in1_strides, output_dtype,
              grad_output->GetDevice());
        }
        if (!grad_input) {
          grad_input = std::make_shared<Tensor>(input1_dims_, output_dtype,
                                                grad_output->GetDevice());
        }
        core::ExecuteStridedMatmulGemm(
            g_prom, /*want_left_trans=*/false, b_in2,
            /*want_right_trans=*/true, grad_input, m, k, n, compute_dtype,
            output_dtype, "MatmulBackwardInput", "grad_output", "other");
      }
    }
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    auto b_in1 = BroadcastBatchDimsZeroCopy(input1, grad_batch_dims);
    bool input2_needs_reduce = false;
    for (size_t i = 0; i + 2 < grad_dims.size(); ++i) {
      if (input2_dims_[i] != grad_dims[i]) {
        CHECK_EQ(input2_dims_[i], 1);
        input2_needs_reduce = true;
      }
    }
    if (device == Device::DeviceType::kCPU) {
      std::vector<int64_t> full_in2_dims = grad_batch_dims;
      full_in2_dims.push_back(input2_dims_[input2_dims_.size() - 2]);
      full_in2_dims.push_back(input2_dims_[input2_dims_.size() - 1]);
      grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardOther"},
          PrepareMatmulCpu(b_in1, "MatmulBackwardOther", "input1"),
          PrepareMatmulCpu(grad_output, "MatmulBackwardOther", "grad_output"),
          full_in2_dims);
      if (input2_needs_reduce) {
        grad_other = ReduceBroadcastBatchDimsCpu(grad_other, input2_dims_);
      }
    } else {
      const bool use_dest2 =
          has_gemm && input2_dest_hint_ && input2_dest_hint_->shared_dest &&
          input2_dest_hint_->shared_dest->AllChunksClaimed();
      const auto target_in2_strides =
          (!use_dest2 && has_gemm)
              ? core::ComputeCompactLayoutMatchingOrder(input2_dims_,
                                                        input2_strides_)
              : std::vector<int64_t>{};
      const bool input2_has_target_perm = !target_in2_strides.empty();
      if ((!use_dest2 && !input2_has_target_perm && !input2_needs_reduce &&
           b_in1->IsContiguous() && grad_output->IsContiguous()) ||
          !has_gemm) {
        grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MatmulBackwardOther"}, b_in1, grad_output, input2_dims_);
      } else {
        const auto &in_dims = b_in1->Dims();
        CHECK_GE(in_dims.size(), 2);
        CHECK_EQ(in_dims.size(), grad_dims.size());
        const int64_t m = in_dims[in_dims.size() - 2];
        const int64_t k = in_dims[in_dims.size() - 1];
        const int64_t n = grad_dims[grad_dims.size() - 1];
        CHECK_EQ(m, grad_dims[grad_dims.size() - 2]);
        CHECK_EQ(k, input2_dims_[input2_dims_.size() - 2]);
        const auto compute_dtype = input1->Dtype();
        const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
        auto g_prom = promote_grad_once(compute_dtype);
        if (use_dest2) {
          if (auto dest_buf =
                  input2_dest_hint_->shared_dest->EnsureBuffer(output_dtype)) {
            grad_other = std::make_shared<Tensor>(
                dest_buf->Storage(), input2_dest_hint_->storage_offset,
                input2_dims_, input2_dest_hint_->strides, output_dtype);
          }
        }
        if (!grad_other && input2_has_target_perm &&
            core::ShouldUseStridedGemmOutput(*b_in1, *g_prom, input2_dims_,
                                             target_in2_strides,
                                             output_dtype)) {
          grad_other = core::AllocateStridedGemmOutput(
              input2_dims_, target_in2_strides, output_dtype,
              grad_output->GetDevice());
        }
        if (!grad_other) {
          grad_other = std::make_shared<Tensor>(input2_dims_, output_dtype,
                                                grad_output->GetDevice());
        }
        core::ExecuteStridedMatmulGemm(
            b_in1, /*want_left_trans=*/true, g_prom,
            /*want_right_trans=*/false, grad_other, k, n, m, compute_dtype,
            output_dtype, "MatmulBackwardOther", "input1", "grad_output");
      }
    }
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
