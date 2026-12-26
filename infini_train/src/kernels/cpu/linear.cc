#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Eigen/Dense"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/linear_validation.h"
#include "infini_train/src/kernels/cpu/matrix_product.h"
#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::cpu {
namespace {
int64_t CheckedMulInt64(int64_t a, int64_t b, const char* name) {
  int64_t product;
  if (a < 0 || b < 0 || __builtin_mul_overflow(a, b, &product)) {
    throw std::overflow_error(std::string(name) + " overflows int64");
  }
  return product;
}

// Return the flattened matrix row stride, or -1 if rows are not affine.
int64_t MatrixRowStride(const Tensor& x) {
  int64_t row_stride = -1, expected = 0;
  for (size_t d = x.Dims().size() - 1; d-- > 0;) {
    if (x.Dims()[d] <= 1) continue;
    if (row_stride < 0) row_stride = expected = x.Strides()[d];
    if (x.Strides()[d] != expected) return -1;
    if (__builtin_mul_overflow(expected, x.Dims()[d], &expected)) return -1;
  }
  return row_stride < 0 ? 0 : row_stride;
}
std::shared_ptr<Tensor> MatrixInput(const std::shared_ptr<Tensor>& x,
                                    const char* op, unsigned arg_index) {
  if (!x->IsContiguous() && MatrixRowStride(*x) < 0) {
    auto packed =
        std::make_shared<Tensor>(x->Dims(), x->Dtype(), x->GetDevice());
    detail::RecordKernelStrideFallback(
        op, *x, StrideFallbackReason::kNonAffineMatrixRows, x->SizeInBytes(),
        arg_index);
    packed->CopyFrom(*x);
    return packed;
  }
  return x;
}
matrix::Input MatrixMap(const std::shared_ptr<Tensor>& x) {
  const auto cols = x->Dims().back();
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < x->Dims().size(); ++d)
    rows = CheckedMulInt64(rows, x->Dims()[d], "MatrixMap rows");
  const auto row_stride = x->IsContiguous() ? cols : MatrixRowStride(*x);
  return matrix::Input(static_cast<const float*>(x->DataPtr()), rows, cols,
                       matrix::Stride(row_stride, x->Strides().back()));
}

struct Operand {
  const std::shared_ptr<Tensor>& tensor;
  unsigned arg;
  bool transpose = false;
};

void LinearProduct(const std::shared_ptr<Tensor>& out, const char* op,
                   Operand left, Operand right) {
  // Hold any packed storage until Eigen has finished reading both maps.
  auto x = MatrixInput(left.tensor, op, left.arg);
  auto y = MatrixInput(right.tensor, op, right.arg);
  auto a = MatrixMap(x);
  auto b = MatrixMap(y);
  matrix::Multiply(
      out->EigenMatrix(), op,
      {left.transpose ? matrix::Transposed(a) : a, *x, left.arg},
      {right.transpose ? matrix::Transposed(b) : b, *y, right.arg});
}

void LinearForwardInto(const std::shared_ptr<Tensor>& output,
                       const std::shared_ptr<Tensor>& input,
                       const std::shared_ptr<Tensor>& weight, bool transpose,
                       const std::shared_ptr<Tensor>& bias, const char* op,
                       unsigned input_arg, unsigned weight_arg) {
  if (!output->NumElements()) return;
  const auto out_features = output->Dims().back();
  LinearProduct(output, op, {input, input_arg},
                {weight, weight_arg, transpose});

  if (bias) {
    const size_t rows = output->NumElements() / out_features;
    for (size_t row = 0; row < rows; ++row)
      for (int64_t col = 0; col < out_features; ++col)
        static_cast<float*>(output->DataPtr())[row * out_features + col] +=
            static_cast<const float*>(
                bias->DataPtr())[bias->ElementOffset(col)];
  }
}

}  // namespace

void LinearForwardOut(const std::shared_ptr<Tensor>& output,
                      const std::shared_ptr<Tensor>& input,
                      const std::shared_ptr<Tensor>& weight, bool transpose,
                      const std::shared_ptr<Tensor>& bias) {
  const auto dims = detail::LinearOutputDims(input, weight, transpose, bias);
  detail::ValidateLinearDestination(output, dims, input->Dtype(), *input,
                                    {input.get(), weight.get(), bias.get()});
  LinearForwardInto(output, input, weight, transpose, bias, "LinearForwardOut",
                    1, 2);
  TensorAccess::BumpVersion(*output);
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor>& input,
                                      const std::shared_ptr<Tensor>& weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor>& bias) {
  const auto dims = detail::LinearOutputDims(input, weight, transpose, bias);
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  LinearForwardInto(output, input, weight, transpose, bias, "LinearForward", 0,
                    1);
  return output;
}

namespace {

void LinearBackwardInputInto(const std::shared_ptr<Tensor>& grad_input,
                             const std::shared_ptr<Tensor>& weight,
                             const std::shared_ptr<Tensor>& grad_output,
                             bool transpose, const char* op,
                             unsigned weight_arg, unsigned grad_arg) {
  if (!grad_input->NumElements()) return;
  LinearProduct(grad_input, op, {grad_output, grad_arg},
                {weight, weight_arg, !transpose});
}

}  // namespace

void LinearBackwardInputOut(const std::shared_ptr<Tensor>& grad_input,
                            const std::shared_ptr<Tensor>& weight,
                            const std::shared_ptr<Tensor>& grad_output,
                            bool transpose, int64_t in_features,
                            int64_t out_features,
                            const std::vector<int64_t>& input_dims) {
  detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                  out_features, input_dims);
  detail::ValidateLinearDestination(
      grad_input, input_dims, detail::LinearInputGradDtype(weight),
      *grad_output, {weight.get(), grad_output.get()});
  LinearBackwardInputInto(grad_input, weight, grad_output, transpose,
                          "LinearBackwardInputOut", 1, 2);
  TensorAccess::BumpVersion(*grad_input);
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor>& weight,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t>& input_dims) {
  detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                  out_features, input_dims);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, detail::LinearInputGradDtype(weight),
                               grad_output->GetDevice());
  LinearBackwardInputInto(grad_input, weight, grad_output, transpose,
                          "LinearBackwardInput", 0, 1);
  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor>& input,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  /*
  transpose:
  grad_weight[out_features, in_features] = grad_output[*, out_features]^T *
  input[*, in_features]

  !transpose:
  grad_weight[in_features, out_features] = input[*, in_features]^T *
  grad_output[*, out_features]
  */
  std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  if (!grad_weight->NumElements()) return grad_weight;
  if (transpose)
    LinearProduct(grad_weight, "LinearBackwardWeight", {grad_output, 1, true},
                  {input, 0});
  else
    LinearProduct(grad_weight, "LinearBackwardWeight", {input, 0, true},
                  {grad_output, 1});
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor>& grad_output, int64_t out_features) {
  /*
  grad_bias[out_features] = grad_output[*, out_features].sum(axis=0)
  */
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                            DataType::kFLOAT32);
  if (!out_features) return grad_bias;
  if (!grad_output->NumElements()) {
    grad_bias->Fill(0.f);
    return grad_bias;
  }
  if (grad_output->IsContiguous()) {
    grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
  } else {
    auto matrix_grad_output = MatrixInput(grad_output, "LinearBackwardBias", 0);
    grad_bias->EigenVector() = MatrixMap(matrix_grad_output).colwise().sum();
  }
  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LINEAR_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)

REGISTER_CPU_LINEAR_KERNEL(LinearForward)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  LinearForwardOut,
                                  infini_train::kernels::cpu::LinearForwardOut,
                                  true, true, infini_train::MutatedArgs<0>(),
                                  infini_train::ContiguousArgs<0>())
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCPU, LinearBackwardInputOut,
    infini_train::kernels::cpu::LinearBackwardInputOut, true, true,
    infini_train::MutatedArgs<0>(), infini_train::ContiguousArgs<0>())
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CPU_LINEAR_KERNEL
