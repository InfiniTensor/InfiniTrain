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
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::kernels::cpu {

namespace {

int64_t ComputeRowOffset(int64_t row_idx, const std::vector<int64_t> &dims,
                         const std::vector<int64_t> &strides) {
  int64_t offset = 0;
  int64_t rem = row_idx;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 2; d >= 0; --d) {
    const int64_t dim_size = dims[static_cast<size_t>(d)];
    const int64_t coord = rem % dim_size;
    rem /= dim_size;
    offset += coord * strides[static_cast<size_t>(d)];
  }
  return offset;
}

}  // namespace

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2u);
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2u);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  if (bias) {
    const auto &bias_dims = bias->Dims();
    CHECK_EQ(bias_dims.size(), 1u);
    CHECK_EQ(bias_dims[0], out_features);
  }

  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  if (input->IsContiguous() && weight->IsContiguous() &&
      (!bias || bias->IsContiguous())) {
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

  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const auto &in_strides = input->Strides();
  const auto &w_strides = weight->Strides();
  const int64_t in_col_stride = in_strides.back();
  const int64_t w_out_stride = transpose ? w_strides[0] : w_strides[1];
  const int64_t w_in_stride = transpose ? w_strides[1] : w_strides[0];
  const int64_t bias_stride = bias ? bias->Strides()[0] : 0;

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *out_ptr = static_cast<float *>(output->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t in_row_off = ComputeRowOffset(row, input_dims, in_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      float acc = b_ptr ? b_ptr[o * bias_stride] : 0.0f;
      for (int64_t k = 0; k < in_features; ++k) {
        acc += in_ptr[in_row_off + k * in_col_stride] *
               w_ptr[o * w_out_stride + k * w_in_stride];
      }
      out_ptr[row * out_features + o] = acc;
    }
  }

  return output;
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2u);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  if (weight->IsContiguous() && grad_output->IsContiguous()) {
    if (transpose) {
      grad_input->EigenMatrix() =
          grad_output->EigenMatrix() * weight->EigenMatrix();
    } else {
      grad_input->EigenMatrix() =
          grad_output->EigenMatrix() * weight->EigenMatrix().transpose();
    }
    return grad_input;
  }

  const auto &go_dims = grad_output->Dims();
  const auto &go_strides = grad_output->Strides();
  const auto &w_strides = weight->Strides();
  const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t go_col_stride = go_strides.back();
  const int64_t w_out_stride = transpose ? w_strides[0] : w_strides[1];
  const int64_t w_in_stride = transpose ? w_strides[1] : w_strides[0];

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t go_row_off = ComputeRowOffset(row, go_dims, go_strides);
    for (int64_t k = 0; k < in_features; ++k) {
      float acc = 0.0f;
      for (int64_t o = 0; o < out_features; ++o) {
        acc += go_ptr[go_row_off + o * go_col_stride] *
               w_ptr[o * w_out_stride + k * w_in_stride];
      }
      gi_ptr[row * in_features + k] = acc;
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);

  if (input->IsContiguous() && grad_output->IsContiguous()) {
    if (transpose) {
      grad_weight->EigenMatrix() =
          grad_output->EigenMatrix().transpose() * input->EigenMatrix();
    } else {
      grad_weight->EigenMatrix() =
          input->EigenMatrix().transpose() * grad_output->EigenMatrix();
    }
    return grad_weight;
  }

  grad_weight->Fill(0.0f);
  const auto &in_dims = input->Dims();
  const auto &go_dims = grad_output->Dims();
  const auto &in_strides = input->Strides();
  const auto &go_strides = grad_output->Strides();
  const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t in_col_stride = in_strides.back();
  const int64_t go_col_stride = go_strides.back();

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gw_ptr = static_cast<float *>(grad_weight->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t in_row_off = ComputeRowOffset(row, in_dims, in_strides);
    const int64_t go_row_off = ComputeRowOffset(row, go_dims, go_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      const float g = go_ptr[go_row_off + o * go_col_stride];
      for (int64_t k = 0; k < in_features; ++k) {
        const float x = in_ptr[in_row_off + k * in_col_stride];
        if (transpose) {
          gw_ptr[o * in_features + k] += g * x;
        } else {
          gw_ptr[k * out_features + o] += x * g;
        }
      }
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                            DataType::kFLOAT32);
  if (grad_output->IsContiguous()) {
    grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
    return grad_bias;
  }

  grad_bias->Fill(0.0f);
  const auto &go_dims = grad_output->Dims();
  const auto &go_strides = grad_output->Strides();
  const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t go_col_stride = go_strides.back();
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t go_row_off = ComputeRowOffset(row, go_dims, go_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      gb_ptr[o] += go_ptr[go_row_off + o * go_col_stride];
    }
  }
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
REGISTER_STRIDE_CAPABILITY(
    infini_train::Device::DeviceType::kCPU, Linear,
    infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CPU_LINEAR_KERNEL
