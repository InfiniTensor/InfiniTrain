#include <stddef.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
// A row-major matrix whose rows and columns may be separated by arbitrary
// strides, which is what a transposed or sliced view looks like.
using StridedMatrixMap = Eigen::Map<
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
    0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;

// The last two dimensions can be read as one matrix when the leading
// dimensions form a dense block, so that every row shares the same stride.
bool IsMatrixViewable(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  if (dims.size() < 2) {
    return false;
  }

  const size_t ndim = dims.size();
  for (size_t i = 0; i + 2 < ndim; ++i) {
    if (strides[i] != strides[i + 1] * dims[i + 1]) {
      return false;
    }
  }

  const int64_t rows = std::accumulate(dims.begin(), dims.end() - 1, 1,
                                       std::multiplies<int64_t>{});
  const int64_t cols = dims[ndim - 1];
  if (rows > 1 && strides[ndim - 2] <= 0) {
    return false;
  }
  if (cols > 1 && strides[ndim - 1] <= 0) {
    return false;
  }
  return true;
}

std::shared_ptr<Tensor> EnsureMatrixViewable(
    const std::shared_ptr<Tensor> &tensor) {
  return IsMatrixViewable(*tensor) ? tensor : tensor->ContiguousCopy();
}

template <typename Fn>
void WithMatrixView(const std::shared_ptr<Tensor> &tensor, Fn &&fn) {
  CHECK(IsMatrixViewable(*tensor));
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t ndim = dims.size();
  const int64_t rows = std::accumulate(dims.begin(), dims.end() - 1, 1,
                                       std::multiplies<int64_t>{});
  const int64_t cols = dims[ndim - 1];

  fn(StridedMatrixMap(static_cast<const float *>(tensor->DataPtr()), rows, cols,
                      Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(
                          strides[ndim - 2], strides[ndim - 1])));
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

  auto viewable_input = EnsureMatrixViewable(input);
  auto viewable_weight = EnsureMatrixViewable(weight);
  WithMatrixView(viewable_input, [&](const auto &input_map) {
    WithMatrixView(viewable_weight, [&](const auto &weight_map) {
      if (transpose) {
        output->EigenMatrix() = input_map * weight_map.transpose();
      } else {
        output->EigenMatrix() = input_map * weight_map;
      }
    });
  });

  if (bias) {
    auto dense_bias = bias->IsContiguous() ? bias : bias->ContiguousCopy();
    output->EigenMatrix().rowwise() += dense_bias->EigenVector();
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

  auto viewable_grad = EnsureMatrixViewable(grad_output);
  auto viewable_weight = EnsureMatrixViewable(weight);
  WithMatrixView(viewable_grad, [&](const auto &grad_map) {
    WithMatrixView(viewable_weight, [&](const auto &weight_map) {
      if (transpose) {
        grad_input->EigenMatrix() = grad_map * weight_map;
      } else {
        grad_input->EigenMatrix() = grad_map * weight_map.transpose();
      }
    });
  });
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

  auto viewable_input = EnsureMatrixViewable(input);
  auto viewable_grad = EnsureMatrixViewable(grad_output);
  WithMatrixView(viewable_input, [&](const auto &input_map) {
    WithMatrixView(viewable_grad, [&](const auto &grad_map) {
      if (transpose) {
        grad_weight->EigenMatrix() = grad_map.transpose() * input_map;
      } else {
        grad_weight->EigenMatrix() = input_map.transpose() * grad_map;
      }
    });
  });
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  /*
  grad_bias[out_features] = grad_output[*, out_features].sum(axis=0)
  */
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                            DataType::kFLOAT32);
  auto viewable_grad = EnsureMatrixViewable(grad_output);
  WithMatrixView(viewable_grad, [&](const auto &grad_map) {
    grad_bias->EigenVector() = grad_map.colwise().sum();
  });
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
