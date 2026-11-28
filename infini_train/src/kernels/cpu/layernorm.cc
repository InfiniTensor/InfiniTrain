#include <stdint.h>

#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/layernorm_layout.h"

namespace infini_train::kernels::cpu {
namespace {

struct FloatInput {
  const Tensor &tensor;
  const float *data;
  bool contiguous;

  explicit FloatInput(const Tensor &value)
      : tensor(value),
        data(static_cast<const float *>(value.DataPtr())),
        contiguous(value.IsContiguous()) {}

  float operator[](size_t index) const {
    return data[contiguous ? index : tensor.LogicalOffset(index)];
  }
};

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  const auto width = LayerNormWidth(*input, *weight, *bias);
  const std::vector<int64_t> rows(input->Dims().begin(),
                                  input->Dims().end() - 1);
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(rows, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(rows, DataType::kFLOAT32);
  if (width == 0) {
    mean->Fill(0);
    rstd->Fill(0);
    return {output, mean, rstd};
  }
  const FloatInput x(*input), w(*weight), b(*bias);
  auto *y = static_cast<float *>(output->DataPtr());
  auto *mean_data = static_cast<float *>(mean->DataPtr());
  auto *rstd_data = static_cast<float *>(rstd->DataPtr());
  for (size_t row = 0; row < mean->NumElements(); ++row) {
    const auto base = row * width;
    float sum = 0.0f;
    for (int64_t i = 0; i < width; ++i) {
      sum += x[base + i];
    }
    const float average = sum / width;
    float variance = 0.0f;
    for (int64_t i = 0; i < width; ++i) {
      const float centered = x[base + i] - average;
      variance += centered * centered;
    }
    const float scale = 1.0f / std::sqrt(variance / width + eps);
    for (int64_t i = 0; i < width; ++i) {
      y[base + i] = ((x[base + i] - average) * scale) * w[i] + b[i];
    }
    mean_data[row] = average;
    rstd_data[row] = scale;
  }
  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &bias,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output) {
  const auto width = LayerNormWidth(*input, *weight, *bias);
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);
  grad_weight->Fill(0);
  grad_bias->Fill(0);
  if (width == 0) {
    return {grad_input, grad_weight, grad_bias};
  }
  const FloatInput x(*input), w(*weight), g(*grad_output);
  const FloatInput mean_data(*mean), rstd_data(*rstd);
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  auto *dw = static_cast<float *>(grad_weight->DataPtr());
  auto *db = static_cast<float *>(grad_bias->DataPtr());
  for (size_t row = 0; row < mean->NumElements(); ++row) {
    const auto base = row * width;
    const float average = mean_data[row];
    const float scale = rstd_data[row];
    float grad_sum = 0.0f;
    float norm_grad_sum = 0.0f;
    for (int64_t i = 0; i < width; ++i) {
      const float normalized = (x[base + i] - average) * scale;
      const float dy = g[base + i];
      const float dn = w[i] * dy;
      grad_sum += dn;
      norm_grad_sum += dn * normalized;
      dw[i] += dy * normalized;
      db[i] += dy;
    }
    const float grad_mean = grad_sum / width;
    const float norm_grad_mean = norm_grad_sum / width;
    for (int64_t i = 0; i < width; ++i) {
      const float normalized = (x[base + i] - average) * scale;
      dx[base + i] =
          (w[i] * g[base + i] - grad_mean - normalized * norm_grad_mean) *
          scale;
    }
  }
  return {grad_input, grad_weight, grad_bias};
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCPU, LayerNormForward,
                            LayerNormForward, OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCPU, LayerNormBackward,
                            LayerNormBackward, OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32,
                            OperandLayout::kStridedFloat32)

}  // namespace infini_train::kernels::cpu
