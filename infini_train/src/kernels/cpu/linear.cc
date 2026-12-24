#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {

namespace {

template <typename T, typename AccT>
Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> LoadMatrix(
    const std::shared_ptr<Tensor> &tensor, int64_t rows, int64_t cols) {
  Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> mat(
      rows, cols);
  const auto *src = static_cast<const T *>(tensor->DataPtr());
  auto *dst = mat.data();
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<AccT>(src[i]);
  }
  return mat;
}

template <typename T, typename AccT>
void StoreMatrix(const Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor> &mat,
                 const std::shared_ptr<Tensor> &tensor) {
  const auto *src = mat.data();
  auto *dst = static_cast<T *>(tensor->DataPtr());
  const size_t n = tensor->NumElements();
  for (size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<T>(src[i]);
  }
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
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2u);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  const DataType dtype = input->Dtype();
  CHECK(weight->Dtype() == dtype);
  if (bias) {
    const auto &bias_dims = bias->Dims();
    CHECK_EQ(bias_dims.size(), 1u);
    CHECK_EQ(bias_dims[0], out_features);
    CHECK(bias->Dtype() == dtype);
  }

  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output = std::make_shared<Tensor>(output_dims, dtype);

  if (dtype == DataType::kFLOAT32) {
    if (transpose) {
      output->EigenMatrix() =
          input->EigenMatrix() * weight->EigenMatrix().transpose();
    } else {
      output->EigenMatrix() = input->EigenMatrix() * weight->EigenMatrix();
    }

    if (bias) {
      output->EigenMatrix().rowwise() += bias->EigenVector();
    }
    return output;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto in_mat = LoadMatrix<T, AccT>(input, bs, in_features);
        const auto w_mat =
            LoadMatrix<T, AccT>(weight, weight_dims[0], weight_dims[1]);
        Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            out_mat = transpose ? (in_mat * w_mat.transpose()).eval()
                                : (in_mat * w_mat).eval();
        if (bias) {
          Eigen::Matrix<AccT, 1, Eigen::Dynamic, Eigen::RowMajor> bias_vec(
              out_features);
          const auto *b_ptr = static_cast<const T *>(bias->DataPtr());
          for (int64_t j = 0; j < out_features; ++j) {
            bias_vec(0, j) = static_cast<AccT>(b_ptr[j]);
          }
          out_mat.rowwise() += bias_vec;
        }
        StoreMatrix<T, AccT>(out_mat, output);
      },
      "CPU LinearForward");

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
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const DataType compute_dtype = weight->Dtype();
  auto grad_output_aligned =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto grad_input = std::make_shared<Tensor>(input_dims, compute_dtype);

  if (compute_dtype == DataType::kFLOAT32) {
    if (transpose) {
      grad_input->EigenMatrix() =
          grad_output_aligned->EigenMatrix() * weight->EigenMatrix();
    } else {
      grad_input->EigenMatrix() = grad_output_aligned->EigenMatrix() *
                                  weight->EigenMatrix().transpose();
    }
    return grad_input;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto go_mat =
            LoadMatrix<T, AccT>(grad_output_aligned, bs, out_features);
        const auto w_mat =
            LoadMatrix<T, AccT>(weight, transpose ? out_features : in_features,
                                transpose ? in_features : out_features);
        Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            gi_mat = transpose ? (go_mat * w_mat).eval()
                               : (go_mat * w_mat.transpose()).eval();
        StoreMatrix<T, AccT>(gi_mat, grad_input);
      },
      "CPU LinearBackwardInput");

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
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2u);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  const DataType compute_dtype = input->Dtype();
  const DataType out_dtype = (compute_dtype == DataType::kFLOAT16 ||
                              compute_dtype == DataType::kBFLOAT16)
                                 ? DataType::kFLOAT32
                                 : compute_dtype;
  auto grad_output_aligned =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = std::make_shared<Tensor>(weight_dims, out_dtype);

  if (compute_dtype == DataType::kFLOAT32) {
    if (transpose) {
      grad_weight->EigenMatrix() =
          grad_output_aligned->EigenMatrix().transpose() * input->EigenMatrix();
    } else {
      grad_weight->EigenMatrix() =
          input->EigenMatrix().transpose() * grad_output_aligned->EigenMatrix();
    }
    return grad_weight;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto in_mat = LoadMatrix<T, AccT>(input, bs, in_features);
        const auto go_mat =
            LoadMatrix<T, AccT>(grad_output_aligned, bs, out_features);
        Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            gw_mat = transpose ? (go_mat.transpose() * in_mat).eval()
                               : (in_mat.transpose() * go_mat).eval();
        StoreMatrix<AccT, AccT>(gw_mat, grad_weight);
      },
      "CPU LinearBackwardWeight");

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  /*
  grad_bias[out_features] = grad_output[*, out_features].sum(axis=0)
  */
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2u);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});
  const DataType compute_dtype = grad_output->Dtype();
  const DataType out_dtype = (compute_dtype == DataType::kFLOAT16 ||
                              compute_dtype == DataType::kBFLOAT16)
                                 ? DataType::kFLOAT32
                                 : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, out_dtype);

  if (compute_dtype == DataType::kFLOAT32) {
    grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
    return grad_bias;
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto go_mat = LoadMatrix<T, AccT>(grad_output, bs, out_features);
        const Eigen::Matrix<AccT, 1, Eigen::Dynamic, Eigen::RowMajor> sum_vec =
            go_mat.colwise().sum();
        auto *dst = static_cast<AccT *>(grad_bias->DataPtr());
        for (int64_t j = 0; j < out_features; ++j) {
          dst[j] = sum_vec(0, j);
        }
      },
      "CPU LinearBackwardBias");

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
