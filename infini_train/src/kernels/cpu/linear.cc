#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Pitch = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
Eigen::Map<const Matrix, 0, Pitch> ReadMatrix(
    const std::shared_ptr<Tensor> &tensor) {
  const auto cols = tensor->Dims().back();
  const auto rows = cols ? tensor->NumElements() / cols : 0;
  const auto info = layout::LinearMatrix(*tensor).value();
  const Pitch stride =
      info.transposed ? Pitch(1, info.leading_dim) : Pitch(info.leading_dim, 1);
  return Eigen::Map<const Matrix, 0, Pitch>(
      static_cast<const float *>(tensor->DataPtr()), rows, cols, stride);
}
}  // namespace

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  /*
  transpose:  output = input * weight^T + bias
  output[*, out_features] = input[*, in_features] * weight[out_features,
  in_features]^T + bias[out_features]

  !transpose: output = input * weight + bias
  output[*, out_features] = input[*, in_features] * weight[in_features,
  out_features] + bias[out_features]
  */

  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
  const int out_features = weight_dims[transpose ? 0 : 1];

  if (bias) {
    const auto &bias_dims = bias->Dims();
    CHECK_EQ(bias_dims.size(), 1);
    CHECK_EQ(bias_dims[0], out_features);
  }

  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  if (!output->NumElements()) {
    return output;
  }
  if (!in_features) {
    // The empty contraction contributes zero, but a bias still broadcasts.
    output->Fill(0.0f);
  } else if (transpose) {
    output->EigenMatrix() = ReadMatrix(input) * ReadMatrix(weight).transpose();
  } else {
    output->EigenMatrix() = ReadMatrix(input) * ReadMatrix(weight);
  }

  if (bias) {
    output->EigenMatrix().rowwise() += bias->EigenVector();
  }

  return output;
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  /*
  transpose: grad_input = grad_output * weight
  grad_input[*, in_features] = grad_output[*, out_features] *
  weight[out_features, in_features]

  !transpose: grad_input = grad_output * weight^T
  grad_input[*, in_features] = grad_output[_, out_features] *
  weight[in_features, out_features]^T
  */
  CHECK_GE(input_dims.size(), 2);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  if (!grad_input->NumElements()) {
    return grad_input;
  }
  if (!out_features) {
    grad_input->Fill(0.0f);
  } else if (transpose) {
    grad_input->EigenMatrix() = grad_output->EigenMatrix() * ReadMatrix(weight);
  } else {
    grad_input->EigenMatrix() =
        grad_output->EigenMatrix() * ReadMatrix(weight).transpose();
  }
  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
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
  if (!grad_weight->NumElements()) {
    return grad_weight;
  }
  if (!input->NumElements()) {
    grad_weight->Fill(0.0f);
  } else if (transpose) {
    grad_weight->EigenMatrix() =
        grad_output->EigenMatrix().transpose() * ReadMatrix(input);
  } else {
    grad_weight->EigenMatrix() =
        ReadMatrix(input).transpose() * grad_output->EigenMatrix();
  }
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  /*
  grad_bias[out_features] = grad_output[*, out_features].sum(axis=0)
  */
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                            DataType::kFLOAT32);
  if (!grad_output->NumElements()) {
    grad_bias->Fill(0.0f);
    return grad_bias;
  }
  grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LINEAR_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LINEAR_KERNEL(LinearForward)
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CPU_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CPU_LINEAR_KERNEL
