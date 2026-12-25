#include <cstdint>
#include <memory>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#ifdef USE_ONEDNN_VISION
#include <cmath>
#include <limits>

#include "mkl_cblas.h"
#endif

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

#ifdef USE_ONEDNN_VISION
namespace {
// Row-major tensor storage is a column-major view of the transpose.
MKL_INT BlasSize(int64_t size) {
  CHECK_GT(size, 0);
  CHECK_LE(size, std::numeric_limits<MKL_INT>::max());
  return static_cast<MKL_INT>(size);
}
}  // namespace
#endif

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

  if (transpose) {
#ifdef USE_ONEDNN_VISION
    const auto k = BlasSize(in_features);
    const auto m = BlasSize(out_features);
    const auto n = BlasSize(input->NumElements() / k);
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(weight->DataPtr()), k,
                static_cast<const float *>(input->DataPtr()), k, 0.0f,
                static_cast<float *>(output->DataPtr()), m);
#else
    output->EigenMatrix() =
        input->EigenMatrix() * weight->EigenMatrix().transpose();
#endif
  } else {
    output->EigenMatrix() = input->EigenMatrix() * weight->EigenMatrix();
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
  if (transpose) {
#ifdef USE_ONEDNN_VISION
    const auto m = BlasSize(in_features);
    const auto k = BlasSize(out_features);
    const auto n = BlasSize(grad_output->NumElements() / k);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(weight->DataPtr()), m,
                static_cast<const float *>(grad_output->DataPtr()), k, 0.0f,
                static_cast<float *>(grad_input->DataPtr()), m);
#else
    grad_input->EigenMatrix() =
        grad_output->EigenMatrix() * weight->EigenMatrix();
#endif
  } else {
    grad_input->EigenMatrix() =
        grad_output->EigenMatrix() * weight->EigenMatrix().transpose();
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
  if (transpose) {
#ifdef USE_ONEDNN_VISION
    const auto m = BlasSize(in_features);
    const auto n = BlasSize(out_features);
    const auto k = BlasSize(input->NumElements() / m);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0f,
                static_cast<const float *>(input->DataPtr()), m,
                static_cast<const float *>(grad_output->DataPtr()), n, 0.0f,
                static_cast<float *>(grad_weight->DataPtr()), m);
#else
    grad_weight->EigenMatrix() =
        grad_output->EigenMatrix().transpose() * input->EigenMatrix();
#endif
  } else {
    grad_weight->EigenMatrix() =
        input->EigenMatrix().transpose() * grad_output->EigenMatrix();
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
  const auto rows = grad_output->EigenMatrix();
  CHECK_EQ(rows.cols(), out_features);
  Eigen::RowVectorXd sum = Eigen::RowVectorXd::Zero(out_features);
  for (int64_t i = 0; i < rows.rows(); ++i) {
    sum += rows.row(i).cast<double>();
  }
  grad_bias->EigenVector() = sum.cast<float>();
#ifdef USE_ONEDNN_VISION
  // Reduce short row blocks in four independent FP32 streams. This keeps
  // rounding consistent with the batch reduction used by the classifier.
  constexpr int kLanes = 4;
  constexpr int kBlock = 16 * kLanes;
  for (int64_t col = 0; col < out_features; ++col) {
    float acc[kLanes] = {};
    int64_t i = 0;
    while (i + kLanes <= rows.rows()) {
      float block[kLanes] = {};
      const int64_t end = i + kBlock;
      for (; i < end && i + kLanes <= rows.rows(); i += kLanes) {
        for (int j = 0; j < kLanes; ++j) block[j] += rows(i + j, col);
      }
      for (int j = 0; j < kLanes; ++j) acc[j] += block[j];
    }
    for (; i < rows.rows(); ++i) acc[0] += rows(i, col);
    // Keep the wide sum when cancellation loses half the significand or
    // when the intermediate FP32 reduction overflows.
    const float reduced = acc[0] + acc[1] + acc[2] + acc[3];
    const double tolerance =
        std::sqrt(std::numeric_limits<float>::epsilon()) * std::abs(sum(col));
    if (std::isfinite(reduced) && std::abs(reduced - sum(col)) <= tolerance) {
      grad_bias->EigenVector()(col) = reduced;
    }
  }
#endif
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
