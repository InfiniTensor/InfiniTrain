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

int64_t ComputeRowOffset(int64_t row, const std::vector<int64_t> &dims,
                         const std::vector<int64_t> &strides) {
  int64_t rem = row;
  int64_t off = 0;
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    const int64_t d = dims[i];
    const int64_t coord = (d > 1) ? (rem % d) : 0;
    rem = (d > 1) ? (rem / d) : rem;
    off += coord * strides[i];
  }
  return off;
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
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  if (bias) {
    const auto &bias_dims = bias->Dims();
    CHECK_EQ(bias_dims.size(), 1);
    CHECK_EQ(bias_dims[0], out_features);
  }

  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1LL, std::multiplies<int64_t>{});
  if (bs == 0 || out_features == 0) {
    return output;
  }

  if (input->IsContiguous() && weight->IsContiguous() &&
      (!bias || bias->IsContiguous())) {
    if (in_features == 0) {
      output->Fill(0.0f);
    } else if (transpose) {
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

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *out_ptr = static_cast<float *>(output->DataPtr());

  const auto &in_strides = input->Strides();
  const int64_t in_sc = in_strides.back();
  const auto &w_strides = weight->Strides();
  // Logical W_eff[in_features, out_features]:
  const int64_t w_si = transpose ? w_strides[1] : w_strides[0];
  const int64_t w_so = transpose ? w_strides[0] : w_strides[1];
  const int64_t b_s = bias ? bias->Strides()[0] : 0;

  for (int64_t r = 0; r < bs; ++r) {
    const int64_t in_roff = ComputeRowOffset(r, input_dims, in_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      float acc = b_ptr ? b_ptr[o * b_s] : 0.0f;
      for (int64_t k = 0; k < in_features; ++k) {
        acc += in_ptr[in_roff + k * in_sc] * w_ptr[k * w_si + o * w_so];
      }
      out_ptr[r * out_features + o] = acc;
    }
  }
  return output;
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1LL, std::multiplies<int64_t>{});
  if (bs == 0 || in_features == 0) {
    return grad_input;
  }
  if (out_features == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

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

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  const auto &go_dims = grad_output->Dims();
  const auto &go_strides = grad_output->Strides();
  const int64_t go_sc = go_strides.back();
  const auto &w_strides = weight->Strides();
  // Logical W_eff[out_features, in_features]:
  const int64_t w_so = transpose ? w_strides[0] : w_strides[1];
  const int64_t w_si = transpose ? w_strides[1] : w_strides[0];

  for (int64_t r = 0; r < bs; ++r) {
    const int64_t go_roff = ComputeRowOffset(r, go_dims, go_strides);
    for (int64_t k = 0; k < in_features; ++k) {
      float acc = 0.0f;
      for (int64_t o = 0; o < out_features; ++o) {
        acc += go_ptr[go_roff + o * go_sc] * w_ptr[o * w_so + k * w_si];
      }
      gi_ptr[r * in_features + k] = acc;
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
  const auto &go_dims = grad_output->Dims();
  const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(), 1LL,
                                     std::multiplies<int64_t>{});
  if (in_features == 0 || out_features == 0) {
    return grad_weight;
  }
  if (bs == 0) {
    grad_weight->Fill(0.0f);
    return grad_weight;
  }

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
  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gw_ptr = static_cast<float *>(grad_weight->DataPtr());

  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const auto &go_strides = grad_output->Strides();
  const int64_t in_sc = in_strides.back();
  const int64_t go_sc = go_strides.back();

  for (int64_t r = 0; r < bs; ++r) {
    const int64_t in_roff = ComputeRowOffset(r, in_dims, in_strides);
    const int64_t go_roff = ComputeRowOffset(r, go_dims, go_strides);
    if (transpose) {
      for (int64_t o = 0; o < out_features; ++o) {
        const float g = go_ptr[go_roff + o * go_sc];
        for (int64_t k = 0; k < in_features; ++k) {
          gw_ptr[o * in_features + k] += g * in_ptr[in_roff + k * in_sc];
        }
      }
    } else {
      for (int64_t k = 0; k < in_features; ++k) {
        const float x = in_ptr[in_roff + k * in_sc];
        for (int64_t o = 0; o < out_features; ++o) {
          gw_ptr[k * out_features + o] += x * go_ptr[go_roff + o * go_sc];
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
  const auto &go_dims = grad_output->Dims();
  const int64_t bs = std::accumulate(go_dims.rbegin() + 1, go_dims.rend(), 1LL,
                                     std::multiplies<int64_t>{});
  if (out_features == 0) {
    return grad_bias;
  }
  if (bs == 0) {
    grad_bias->Fill(0.0f);
    return grad_bias;
  }
  if (grad_output->IsContiguous()) {
    grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
    return grad_bias;
  }
  grad_bias->Fill(0.0f);
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_bias->DataPtr());
  const auto &go_strides = grad_output->Strides();
  const int64_t go_sc = go_strides.back();
  for (int64_t r = 0; r < bs; ++r) {
    const int64_t go_roff = ComputeRowOffset(r, go_dims, go_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      gb_ptr[o] += go_ptr[go_roff + o * go_sc];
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

#undef REGISTER_CPU_LINEAR_KERNEL
