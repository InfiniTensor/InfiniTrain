#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

int64_t CeilLog2(int64_t size) {
  if (size <= 1) {
    return 0;
  }
  const auto value = static_cast<unsigned long long>(size - 1);
  return 64 - __builtin_clzll(value);
}

// PyTorch's CPU `sum(dim=0)` uses ATen's scalar row-reduction cascade
// (ilp_factor=4, multi_row_sum with 4 cascade levels). Reproducing that
// accumulation order keeps Linear bias gradients bitwise aligned.
float RowSumCascade(const float *data, int64_t stride, int64_t size) {
  constexpr int64_t kIlpFactor = 4;
  constexpr int64_t kNumLevels = 4;
  const int64_t size_ilp = size / kIlpFactor;
  const int64_t level_power =
      std::max<int64_t>(4, CeilLog2(size_ilp) / kNumLevels);
  const int64_t level_step = int64_t{1} << level_power;
  const int64_t level_mask = level_step - 1;

  std::array<std::array<float, kIlpFactor>, kNumLevels> acc{};
  int64_t i = 0;
  for (; i + level_step <= size_ilp;) {
    for (int64_t j = 0; j < level_step; ++j, ++i) {
      for (int64_t k = 0; k < kIlpFactor; ++k) {
        acc[0][k] += data[(i * kIlpFactor + k) * stride];
      }
    }
    for (int64_t level = 1; level < kNumLevels; ++level) {
      for (int64_t k = 0; k < kIlpFactor; ++k) {
        acc[level][k] += acc[level - 1][k];
        acc[level - 1][k] = 0.0f;
      }
      const int64_t mask = level_mask << (level * level_power);
      if ((i & mask) != 0) {
        break;
      }
    }
  }
  for (; i < size_ilp; ++i) {
    for (int64_t k = 0; k < kIlpFactor; ++k) {
      acc[0][k] += data[(i * kIlpFactor + k) * stride];
    }
  }
  for (int64_t level = 1; level < kNumLevels; ++level) {
    for (int64_t k = 0; k < kIlpFactor; ++k) {
      acc[0][k] += acc[level][k];
    }
  }

  std::array<float, kIlpFactor> partials = acc[0];
  for (int64_t k = 0; k < kIlpFactor; ++k) {
    partials[k] = acc[0][k];
  }
  for (int64_t index = size_ilp * kIlpFactor; index < size; ++index) {
    partials[0] += data[index * stride];
  }
  for (int64_t k = 1; k < kIlpFactor; ++k) {
    partials[0] += partials[k];
  }
  return partials[0];
}

// PyTorch CPU Linear uses MKL sgemm for `weight @ input^T`. For the vision
// head layouts MKL accumulates the reduction dimension in 16 lanes (k % 16).
// The final horizontal reduction tree depends on the batch layout: single-row
// (gemv-style) calls fold stride-8 pairs first, while multi-row calls combine
// stride-4 groups sequentially before the 4-way tree. Reproducing both trees
// keeps the classifier output bitwise aligned with PyTorch CPU.
float HorizontalReduce16(const std::array<float, 16> &lanes, bool single_row) {
  if (single_row) {
    float pairs[8];
    for (int j = 0; j < 8; ++j) {
      pairs[j] = lanes[j] + lanes[j + 8];
    }
    const float g0 = pairs[0] + pairs[4];
    const float g1 = pairs[1] + pairs[5];
    const float g2 = pairs[2] + pairs[6];
    const float g3 = pairs[3] + pairs[7];
    return (g0 + g2) + (g1 + g3);
  }
  float groups[4];
  for (int j = 0; j < 4; ++j) {
    groups[j] = ((lanes[j] + lanes[j + 4]) + lanes[j + 8]) + lanes[j + 12];
  }
  return (groups[0] + groups[1]) + (groups[2] + groups[3]);
}

// Only use the scalar MKL-reduction-order path for small vision classifier
// shapes. Larger GEMMs (e.g. Transformer projections and LM heads) stay on
// multi-threaded vectorized Eigen GEMM to avoid severe CPU throughput
// regressions.
bool UseMklOrderSmallLinear(int64_t rows, int64_t in_features,
                            int64_t out_features) {
  return rows <= 256 && out_features <= 256 && in_features <= 2048 &&
         rows * in_features * out_features <= 4LL * 1024 * 1024;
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

  if (transpose && input->Dtype() == DataType::kFLOAT32 &&
      weight->Dtype() == DataType::kFLOAT32 &&
      UseMklOrderSmallLinear(input->NumElements() / in_features, in_features,
                             out_features)) {
    const int64_t rows = input->NumElements() / in_features;
    const float *input_ptr = static_cast<const float *>(input->DataPtr());
    const float *weight_ptr = static_cast<const float *>(weight->DataPtr());
    const float *bias_ptr =
        bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
    float *output_ptr = static_cast<float *>(output->DataPtr());
    for (int64_t row = 0; row < rows; ++row) {
      const float *input_row = input_ptr + row * in_features;
      float *output_row = output_ptr + row * out_features;
      for (int64_t out = 0; out < out_features; ++out) {
        const float *weight_row = weight_ptr + out * in_features;
        std::array<float, 16> lanes{};
        for (int64_t k = 0; k < in_features; ++k) {
          const int lane = static_cast<int>(k & 15);
          lanes[lane] = std::fmaf(input_row[k], weight_row[k], lanes[lane]);
        }
        float value = HorizontalReduce16(lanes, rows == 1);
        if (bias_ptr) {
          value += bias_ptr[out];
        }
        output_row[out] = value;
      }
    }
    return output;
  }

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
  if (transpose && weight->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      UseMklOrderSmallLinear(grad_input->NumElements() / in_features,
                             in_features, out_features)) {
    const int64_t rows = grad_input->NumElements() / in_features;
    const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
    const float *weight_ptr = static_cast<const float *>(weight->DataPtr());
    float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());
    for (int64_t row = 0; row < rows; ++row) {
      const float *grad_row = grad_ptr + row * out_features;
      float *dx_row = grad_input_ptr + row * in_features;
      for (int64_t k = 0; k < in_features; ++k) {
        float sum = 0.0f;
        if (rows == 1) {
          // MKL's single-column SGEMM(N,N,m=in_features,n=1,k=out_features)
          // kernel accumulates reduction strips of 8 and adds their partial
          // sums in order; matching that keeps the classifier input gradient
          // bitwise aligned with PyTorch CPU.
          for (int64_t out_start = 0; out_start < out_features;
               out_start += 8) {
            const int64_t out_end = std::min(out_start + 8, out_features);
            float block = 0.0f;
            for (int64_t out = out_start; out < out_end; ++out) {
              block = std::fmaf(grad_row[out],
                                weight_ptr[out * in_features + k], block);
            }
            sum += block;
          }
        } else {
          // Multi-row SGEMM uses the regular microkernel which accumulates
          // the reduction dimension sequentially.
          for (int64_t out = 0; out < out_features; ++out) {
            sum = std::fmaf(grad_row[out], weight_ptr[out * in_features + k],
                            sum);
          }
        }
        dx_row[k] = sum;
      }
    }
    return grad_input;
  }
  if (transpose) {
    grad_input->EigenMatrix() =
        grad_output->EigenMatrix() * weight->EigenMatrix();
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
  if (transpose && input->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      UseMklOrderSmallLinear(input->NumElements() / in_features, in_features,
                             out_features)) {
    const int64_t rows = input->NumElements() / in_features;
    const float *input_ptr = static_cast<const float *>(input->DataPtr());
    const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
    float *grad_weight_ptr = static_cast<float *>(grad_weight->DataPtr());
    for (int64_t out = 0; out < out_features; ++out) {
      float *dw_row = grad_weight_ptr + out * in_features;
      for (int64_t k = 0; k < in_features; ++k) {
        float sum = 0.0f;
        for (int64_t row = 0; row < rows; ++row) {
          sum = std::fmaf(grad_ptr[row * out_features + out],
                          input_ptr[row * in_features + k], sum);
        }
        dw_row[k] = sum;
      }
    }
    return grad_weight;
  }
  if (transpose) {
    grad_weight->EigenMatrix() =
        grad_output->EigenMatrix().transpose() * input->EigenMatrix();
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
  if (grad_output->Dtype() == DataType::kFLOAT32) {
    const int64_t rows = grad_output->NumElements() / out_features;
    const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
    float *bias_ptr = static_cast<float *>(grad_bias->DataPtr());
    for (int64_t out = 0; out < out_features; ++out) {
      bias_ptr[out] = RowSumCascade(grad_ptr + out, out_features, rows);
    }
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
