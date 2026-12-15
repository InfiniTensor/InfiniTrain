#include "infini_train/include/autograd/matmul.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {

namespace {

std::shared_ptr<Tensor> MakeTransposeLast2DView(
    const std::shared_ptr<Tensor> &t) {
  auto dims = t->Dims();
  auto strides = t->Strides();
  const size_t ndim = dims.size();
  CHECK_GE(ndim, 2u);
  std::swap(dims[ndim - 2], dims[ndim - 1]);
  std::swap(strides[ndim - 2], strides[ndim - 1]);
  return Tensor::MakeView(*t, t->StorageOffset(), std::move(dims),
                          std::move(strides));
}

// Dispatches C = X @ Y directly via {device, "Gemm"} across both CUDA and
// PrivateUse1 (MACA) backends without materializing transposed/strided inputs
// when their matrix & batch strides satisfy BLAS requirements.
std::shared_ptr<Tensor> DispatchStridedGemmMatmul(
    const std::string &op_name, const std::shared_ptr<Tensor> &x_in,
    const std::shared_ptr<Tensor> &y_in, DataType output_dtype) {
  const auto &x_dims = x_in->Dims();
  const auto &y_dims = y_in->Dims();
  CHECK_GE(x_dims.size(), 2u);
  CHECK_EQ(x_dims.size(), y_dims.size());

  const size_t ndim = x_dims.size();
  const int64_t m = x_dims[ndim - 2];
  const int64_t k = x_dims[ndim - 1];
  CHECK_EQ(k, y_dims[ndim - 2]);
  const int64_t n = y_dims[ndim - 1];

  const int64_t bs = std::accumulate(x_dims.rbegin() + 2, x_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(x_dims[i], y_dims[i]) << "Batch dims must match";
  }

  const Device device = x_in->GetDevice();
  std::shared_ptr<Tensor> x = x_in;
  std::shared_ptr<Tensor> y = y_in;

  auto x_layout = utils::TryExtractBlasLayout(*x);
  if (!x_layout.valid) {
    utils::StrideFeedback::Instance().Record(
        device.type(), op_name, utils::StrideEventKind::kContiguousFallback,
        x_layout.has_nested_batches ? "lhs non-uniform nested batch strides"
                                    : "lhs non-BLAS matrix strides");
    x = x->Contiguous();
    x_layout = utils::TryExtractBlasLayout(*x);
  } else if (!x->IsContiguous()) {
    utils::StrideFeedback::Instance().Record(
        device.type(), op_name, utils::StrideEventKind::kZeroCopyHit);
  }

  auto y_layout = utils::TryExtractBlasLayout(*y);
  if (!y_layout.valid) {
    utils::StrideFeedback::Instance().Record(
        device.type(), op_name, utils::StrideEventKind::kContiguousFallback,
        y_layout.has_nested_batches ? "rhs non-uniform nested batch strides"
                                    : "rhs non-BLAS matrix strides");
    y = y->Contiguous();
    y_layout = utils::TryExtractBlasLayout(*y);
  } else if (!y->IsContiguous()) {
    utils::StrideFeedback::Instance().Record(
        device.type(), op_name, utils::StrideEventKind::kZeroCopyHit);
  }

  CHECK(x_layout.valid && y_layout.valid);

  std::vector<int64_t> out_dims = x_dims;
  out_dims[ndim - 1] = n;
  auto output = std::make_shared<Tensor>(out_dims, output_dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }

  // Column-major BLAS identity for Row-Major C(m, n) = X(m, k) @ Y(k, n):
  //   C^T(n, m) = Y^T(n, k) @ X^T(k, m).
  // A represents Y (row-major => Y^T already col-major => kNoTranspose;
  //                 col-major => Y in col-major => kTranspose).
  // B represents X (row-major => X^T already col-major => kNoTranspose;
  //                 col-major => X in col-major => kTranspose).
  kernels::GemmParams params{
      .trans_a = y_layout.is_col_major ? kernels::GemmTranspose::kTranspose
                                       : kernels::GemmTranspose::kNoTranspose,
      .trans_b = x_layout.is_col_major ? kernels::GemmTranspose::kTranspose
                                       : kernels::GemmTranspose::kNoTranspose,
      .m = static_cast<int>(n),
      .n = static_cast<int>(m),
      .k = static_cast<int>(k),
      .A = y->DataPtr(),
      .lda = static_cast<int>(y_layout.ld),
      .B = x->DataPtr(),
      .ldb = static_cast<int>(x_layout.ld),
      .C = output->DataPtr(),
      .ldc = static_cast<int>(n),
      .alpha = 1.0f,
      .beta = 0.0f,
      .batch_count = static_cast<int>(bs),
      .stride_a = bs > 1 ? static_cast<long long>(y_layout.batch_stride) : 0LL,
      .stride_b = bs > 1 ? static_cast<long long>(x_layout.batch_stride) : 0LL,
      .stride_c = bs > 1 ? static_cast<long long>(m * n) : 0LL,
      .input_dtype = x->Dtype(),
      .output_dtype = output_dtype,
  };

  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
  return output;
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2u);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  const auto device_type = input1->GetDevice().type();
  if ((!input1->IsContiguous() || !input2->IsContiguous()) &&
      Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    return {DispatchStridedGemmMatmul("MatmulForward", input1, input2,
                                      input1->Dtype())};
  }

  const auto lhs = utils::EnsureLayout("Matmul", input1,
                                       utils::StrideSupportLevel::kFullStride);
  const auto rhs = utils::EnsureLayout("Matmul", input2,
                                       utils::StrideSupportLevel::kFullStride);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "MatmulForward"}, lhs, rhs)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];
  const auto &output = output_tensors[0];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = input1^T @ grad_output, so input1 is needed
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
  CHECK_EQ(saved_tensors.size(), 2u);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1u);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  const auto device_type = grad_output->GetDevice().type();
  const bool has_gemm = Dispatcher::Instance().HasKernel({device_type, "Gemm"});

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    if (has_gemm && (!input2->IsContiguous() || !grad_output->IsContiguous())) {
      const DataType compute_dtype = input2->Dtype();
      auto grad_promoted =
          grad_output->Dtype() == compute_dtype
              ? grad_output
              : std::make_shared<Tensor>(grad_output->To(compute_dtype));
      const DataType output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                        ? DataType::kFLOAT32
                                        : compute_dtype;
      auto other_t = MakeTransposeLast2DView(input2);
      grad_input = DispatchStridedGemmMatmul(
          "MatmulBackwardInput", grad_promoted, other_t, output_dtype);
    } else {
      const auto other_g = utils::EnsureLayout(
          "Matmul", input2, utils::StrideSupportLevel::kFullStride);
      const auto go_g = utils::EnsureLayout(
          "Matmul", grad_output, utils::StrideSupportLevel::kFullStride);
      grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device_type, "MatmulBackwardInput"}, other_g, go_g, input1_dims_);
    }
  }

  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    if (has_gemm && (!input1->IsContiguous() || !grad_output->IsContiguous())) {
      const DataType compute_dtype = input1->Dtype();
      auto grad_promoted =
          grad_output->Dtype() == compute_dtype
              ? grad_output
              : std::make_shared<Tensor>(grad_output->To(compute_dtype));
      const DataType output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                        ? DataType::kFLOAT32
                                        : compute_dtype;
      auto input1_t = MakeTransposeLast2DView(input1);
      grad_other = DispatchStridedGemmMatmul(
          "MatmulBackwardOther", input1_t, grad_promoted, output_dtype);
    } else {
      const auto in1_g = utils::EnsureLayout(
          "Matmul", input1, utils::StrideSupportLevel::kFullStride);
      const auto go_g = utils::EnsureLayout(
          "Matmul", grad_output, utils::StrideSupportLevel::kFullStride);
      grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device_type, "MatmulBackwardOther"}, in1_g, go_g, input2_dims_);
    }
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
