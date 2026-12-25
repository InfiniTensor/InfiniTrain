#include <stddef.h>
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

namespace infini_train::kernels::cpu {
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CHECK(!input->Dims().empty());
  auto prefix = input->Dims();
  const int64_t width = prefix.back();
  prefix.pop_back();
  CHECK_GT(width, 0);
  CHECK_LE(width, weight->Dims().at(0));
  CHECK_LE(width, bias->Dims().at(0));
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(prefix, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(prefix, DataType::kFLOAT32);
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *b = static_cast<const float *>(bias->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  auto *means = static_cast<float *>(mean->DataPtr());
  auto *scales = static_cast<float *>(rstd->DataPtr());
  const auto step = input->Strides().back();
  const bool dense = input->IsContiguous();
  for (size_t row = 0; row < mean->NumElements(); ++row) {
    const auto base = dense ? row * width : input->LogicalOffset(row * width);
    float m = 0.0f;
    for (int64_t col = 0; col < width; ++col) {
      m += x[base + col * step];
    }
    m /= width;
    float variance = 0.0f;
    for (int64_t col = 0; col < width; ++col) {
      const float centered = x[base + col * step] - m;
      variance += centered * centered;
    }
    float scale = 1.0f / sqrtf(variance / width + eps);
    means[row] = m;
    scales[row] = scale;
    for (int64_t col = 0; col < width; ++col) {
      y[row * width + col] =
          (x[base + col * step] - m) * scale * w[col] + b[col];
    }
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
  const auto width = input->Dims().back();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);
  grad_weight->Fill(0.0f);
  grad_bias->Fill(0.0f);
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *means = static_cast<const float *>(mean->DataPtr());
  const auto *scales = static_cast<const float *>(rstd->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  auto *dw = static_cast<float *>(grad_weight->DataPtr());
  auto *db = static_cast<float *>(grad_bias->DataPtr());
  const auto step = input->Strides().back();
  const bool dense = input->IsContiguous();
  for (size_t row = 0; row < mean->NumElements(); ++row) {
    const auto base = dense ? row * width : input->LogicalOffset(row * width);
    auto norm = [&](int64_t col) {
      return (x[base + col * step] - means[row]) * scales[row];
    };
    float sum = 0.0f, projection = 0.0f;
    for (int64_t col = 0; col < width; ++col) {
      const float g = dy[row * width + col];
      const float z = norm(col);
      sum += g * w[col];
      projection += g * w[col] * z;
      db[col] += g;
      dw[col] += g * z;
    }
    for (int64_t col = 0; col < width; ++col) {
      const size_t i = row * width + col;
      dx[i] =
          (dy[i] * w[col] - sum / width - norm(col) * (projection / width)) *
          scales[row];
    }
  }
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
