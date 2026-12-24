#include "infini_train/include/autograd/linear.h"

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

// Collapse leading dims of an ND tensor into a 2D view (rows, cols) if its
// strides are view-compatible and BLAS-compatible; otherwise materialize once.
std::pair<std::shared_ptr<Tensor>, utils::BlasMatrixLayout> PrepareBlas2D(
    const std::string &op_name, const std::shared_ptr<Tensor> &tensor,
    int64_t rows, int64_t cols) {
  const auto device_type = tensor->GetDevice().type();
  auto view_res =
      utils::ComputeViewStrides(tensor->Dims(), tensor->Strides(), {rows, cols});
  if (view_res.has_value()) {
    auto view_2d = Tensor::MakeView(*tensor, tensor->StorageOffset(),
                                    std::move(view_res->first),
                                    std::move(view_res->second));
    auto layout = utils::TryExtractBlasLayout(*view_2d);
    if (layout.valid) {
      if (!tensor->IsContiguous()) {
        utils::StrideFeedback::Instance().Record(
            device_type, op_name, utils::StrideEventKind::kZeroCopyHit);
      }
      return {std::move(view_2d), layout};
    }
  }

  utils::StrideFeedback::Instance().Record(
      device_type, op_name, utils::StrideEventKind::kContiguousFallback,
      "cannot collapse leading dims to BLAS 2D matrix");
  auto contig = tensor->Contiguous();
  auto contig_2d = Tensor::MakeView(*contig, contig->StorageOffset(),
                                    {rows, cols}, {cols, 1});
  auto layout = utils::TryExtractBlasLayout(*contig_2d);
  CHECK(layout.valid);
  return {std::move(contig_2d), layout};
}

std::shared_ptr<Tensor> MakeTranspose2DView(const std::shared_ptr<Tensor> &t) {
  const auto &dims = t->Dims();
  const auto &strides = t->Strides();
  CHECK_EQ(dims.size(), 2u);
  return Tensor::MakeView(*t, t->StorageOffset(), {dims[1], dims[0]},
                          {strides[1], strides[0]});
}

void RunGemm2D(const Device &device, const std::shared_ptr<Tensor> &x,
               const utils::BlasMatrixLayout &x_layout,
               const std::shared_ptr<Tensor> &y,
               const utils::BlasMatrixLayout &y_layout,
               const std::shared_ptr<Tensor> &out, int64_t m, int64_t n,
               int64_t k) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }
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
      .C = out->DataPtr(),
      .ldc = static_cast<int>(n),
      .alpha = 1.0f,
      .beta = 0.0f,
      .batch_count = 1,
      .stride_a = 0,
      .stride_b = 0,
      .stride_c = 0,
      .input_dtype = x->Dtype(),
      .output_dtype = out->Dtype(),
  };
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
}

}  // namespace

namespace linear {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                bool transpose,
                                const std::shared_ptr<Tensor> &bias) {
  const Device device = input->GetDevice();
  const auto device_type = device.type();
  const bool any_non_contig =
      !input->IsContiguous() || !weight->IsContiguous() ||
      (bias && !bias->IsContiguous());

  if (any_non_contig && Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2u);
    const int64_t bs = std::accumulate(input_dims.rbegin() + 1,
                                       input_dims.rend(), int64_t{1},
                                       std::multiplies<int64_t>{});
    const int64_t in_features = input_dims.back();
    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2u);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    auto [x_2d, x_layout] =
        PrepareBlas2D("LinearForward", input, bs, in_features);
    auto w_eff = transpose ? MakeTranspose2DView(weight) : weight;
    auto [y_2d, y_layout] =
        PrepareBlas2D("LinearForward", w_eff, in_features, out_features);

    auto out_dims = input_dims;
    out_dims.back() = out_features;
    auto output = std::make_shared<Tensor>(out_dims, input->Dtype(), device);
    RunGemm2D(device, x_2d, x_layout, y_2d, y_layout, output, bs, out_features,
              in_features);
    if (bias) {
      auto bias_ready = utils::EnsureLayout(
          "Elementwise", bias, utils::StrideSupportLevel::kFullStride);
      output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device_type, "AddForward"}, output, bias_ready);
    }
    return output;
  }

  const auto in_g = utils::EnsureLayout("Linear", input,
                                        utils::StrideSupportLevel::kFullStride);
  const auto w_g = utils::EnsureLayout("Linear", weight,
                                       utils::StrideSupportLevel::kFullStride);
  const auto b_g =
      bias ? utils::EnsureLayout("Linear", bias,
                                 utils::StrideSupportLevel::kFullStride)
           : nullptr;
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "LinearForward"}, in_g, w_g, transpose, b_g);
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  const Device device = grad_output->GetDevice();
  const auto device_type = device.type();
  if ((!weight->IsContiguous() || !grad_output->IsContiguous()) &&
      Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    const int64_t bs = std::accumulate(input_dims.rbegin() + 1,
                                       input_dims.rend(), int64_t{1},
                                       std::multiplies<int64_t>{});
    const DataType compute_dtype = weight->Dtype();
    auto go_promoted =
        grad_output->Dtype() == compute_dtype
            ? grad_output
            : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    const DataType output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
    auto [go_2d, go_layout] =
        PrepareBlas2D("LinearBackwardInput", go_promoted, bs, out_features);
    auto w_eff = transpose ? weight : MakeTranspose2DView(weight);
    auto [w_2d, w_layout] = PrepareBlas2D("LinearBackwardInput", w_eff,
                                          out_features, in_features);

    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, device);
    RunGemm2D(device, go_2d, go_layout, w_2d, w_layout, grad_input, bs,
              in_features, out_features);
    return grad_input;
  }

  const auto w_g = utils::EnsureLayout("Linear", weight,
                                       utils::StrideSupportLevel::kFullStride);
  const auto go_g = utils::EnsureLayout(
      "Linear", grad_output, utils::StrideSupportLevel::kFullStride);
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "LinearBackwardInput"}, w_g, go_g, transpose, in_features,
      out_features, input_dims);
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const Device device = grad_output->GetDevice();
  const auto device_type = device.type();
  if ((!input->IsContiguous() || !grad_output->IsContiguous()) &&
      Dispatcher::Instance().HasKernel({device_type, "Gemm"})) {
    const auto &go_dims = grad_output->Dims();
    const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(),
                                       int64_t{1}, std::multiplies<int64_t>{});
    const DataType compute_dtype = input->Dtype();
    auto go_promoted =
        grad_output->Dtype() == compute_dtype
            ? grad_output
            : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    const DataType output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
    const std::vector<int64_t> weight_dims =
        transpose ? std::vector<int64_t>{out_features, in_features}
                  : std::vector<int64_t>{in_features, out_features};
    auto grad_weight =
        std::make_shared<Tensor>(weight_dims, output_dtype, device);

    auto [in_2d, in_layout] =
        PrepareBlas2D("LinearBackwardWeight", input, bs, in_features);
    auto [go_2d, go_layout] =
        PrepareBlas2D("LinearBackwardWeight", go_promoted, bs, out_features);

    if (transpose) {
      // grad_weight[out, in] = go_2d^T[out, bs] @ in_2d[bs, in]
      auto go_t = MakeTranspose2DView(go_2d);
      auto go_t_layout = utils::TryExtractBlasLayout(*go_t);
      RunGemm2D(device, go_t, go_t_layout, in_2d, in_layout, grad_weight,
                out_features, in_features, bs);
    } else {
      // grad_weight[in, out] = in_2d^T[in, bs] @ go_2d[bs, out]
      auto in_t = MakeTranspose2DView(in_2d);
      auto in_t_layout = utils::TryExtractBlasLayout(*in_t);
      RunGemm2D(device, in_t, in_t_layout, go_2d, go_layout, grad_weight,
                in_features, out_features, bs);
    }
    return grad_weight;
  }

  const auto in_g = utils::EnsureLayout("Linear", input,
                                        utils::StrideSupportLevel::kFullStride);
  const auto go_g = utils::EnsureLayout(
      "Linear", grad_output, utils::StrideSupportLevel::kFullStride);
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "LinearBackwardWeight"}, in_g, go_g, transpose, in_features,
      out_features);
}

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_features) {
  const auto go_g = utils::EnsureLayout(
      "Linear", grad_output, utils::StrideSupportLevel::kFullStride);
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {go_g->GetDevice().type(), "LinearBackwardBias"}, go_g, out_features);
}
}  // namespace linear

std::vector<std::shared_ptr<Tensor>> Linear::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2u);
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
}

std::vector<std::shared_ptr<Tensor>> Linear::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2u);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1u);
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

  if (need_grad_input) {
    grad_input =
        linear::BackwardInput(weight, grad_output, /*transpose=*/true,
                              in_features_, out_features_, input_dims_);
  }
  if (need_grad_weight) {
    grad_weight = linear::BackwardWeight(input, grad_output, /*transpose=*/true,
                                         in_features_, out_features_);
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
