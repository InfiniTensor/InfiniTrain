#include <cstdint>
#include <memory>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::kernels::cpu {
namespace {
int64_t OuterRowOffset(int64_t row_idx, int64_t cols,
                       const std::vector<int64_t> &dims,
                       const std::vector<int64_t> &contig_strides,
                       const std::vector<int64_t> &strides) {
  return common::cpu::LinearToStridedOffset(row_idx * cols, dims.size(),
                                            dims.data(), contig_strides.data(),
                                            strides.data());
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

  const int64_t bs = input->NumElements() / in_features;
  const auto in_contig = TensorImpl::ComputeContiguousStrides(input_dims);
  const auto &in_strides = input->Strides();
  const auto &w_strides = weight->Strides();
  const int64_t w_sr = w_strides[0];
  const int64_t w_sc = w_strides[1];
  const int64_t in_sc = in_strides.back();
  const int64_t bias_s = bias ? bias->Strides()[0] : 0;

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *out_ptr = static_cast<float *>(output->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t in_row_base =
        OuterRowOffset(row, in_features, input_dims, in_contig, in_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      float acc = b_ptr ? b_ptr[o * bias_s] : 0.0f;
      for (int64_t i = 0; i < in_features; ++i) {
        const int64_t w_off =
            transpose ? (o * w_sr + i * w_sc) : (i * w_sr + o * w_sc);
        acc += in_ptr[in_row_base + i * in_sc] * w_ptr[w_off];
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
  if (grad_output->IsContiguous() && weight->IsContiguous()) {
    if (transpose) {
      grad_input->EigenMatrix() =
          grad_output->EigenMatrix() * weight->EigenMatrix();
    } else {
      grad_input->EigenMatrix() =
          grad_output->EigenMatrix() * weight->EigenMatrix().transpose();
    }
    return grad_input;
  }

  const auto &g_dims = grad_output->Dims();
  const auto &g_strides = grad_output->Strides();
  const auto g_contig = TensorImpl::ComputeContiguousStrides(g_dims);
  const auto &w_strides = weight->Strides();
  const int64_t bs = grad_output->NumElements() / out_features;
  const int64_t g_sc = g_strides.back();
  const int64_t w_sr = w_strides[0];
  const int64_t w_sc = w_strides[1];

  const auto *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t g_row_base =
        OuterRowOffset(row, out_features, g_dims, g_contig, g_strides);
    for (int64_t i = 0; i < in_features; ++i) {
      float acc = 0.0f;
      for (int64_t o = 0; o < out_features; ++o) {
        const int64_t w_off =
            transpose ? (o * w_sr + i * w_sc) : (i * w_sr + o * w_sc);
        acc += g_ptr[g_row_base + o * g_sc] * w_ptr[w_off];
      }
      gi_ptr[row * in_features + i] = acc;
    }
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
  const auto &in_strides = input->Strides();
  const auto in_contig = TensorImpl::ComputeContiguousStrides(in_dims);
  const auto &g_dims = grad_output->Dims();
  const auto &g_strides = grad_output->Strides();
  const auto g_contig = TensorImpl::ComputeContiguousStrides(g_dims);
  const int64_t bs = input->NumElements() / in_features;
  const int64_t in_sc = in_strides.back();
  const int64_t g_sc = g_strides.back();

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gw_ptr = static_cast<float *>(grad_weight->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t in_row_base =
        OuterRowOffset(row, in_features, in_dims, in_contig, in_strides);
    const int64_t g_row_base =
        OuterRowOffset(row, out_features, g_dims, g_contig, g_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      const float g_val = g_ptr[g_row_base + o * g_sc];
      for (int64_t i = 0; i < in_features; ++i) {
        const float in_val = in_ptr[in_row_base + i * in_sc];
        const int64_t gw_off =
            transpose ? (o * in_features + i) : (i * out_features + o);
        gw_ptr[gw_off] += g_val * in_val;
      }
    }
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
  if (grad_output->IsContiguous()) {
    grad_bias->EigenVector() = grad_output->EigenMatrix().colwise().sum();
    return grad_bias;
  }

  grad_bias->Fill(0.0f);
  const auto &g_dims = grad_output->Dims();
  const auto &g_strides = grad_output->Strides();
  const auto g_contig = TensorImpl::ComputeContiguousStrides(g_dims);
  const int64_t bs = grad_output->NumElements() / out_features;
  const int64_t g_sc = g_strides.back();
  const auto *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t row = 0; row < bs; ++row) {
    const int64_t g_row_base =
        OuterRowOffset(row, out_features, g_dims, g_contig, g_strides);
    for (int64_t o = 0; o < out_features; ++o) {
      gb_ptr[o] += g_ptr[g_row_base + o * g_sc];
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
