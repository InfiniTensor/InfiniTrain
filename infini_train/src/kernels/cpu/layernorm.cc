#include <cmath>
#include <cstdint>
#include <limits>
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
                 const std::shared_ptr<Tensor> &bias, float eps) {
  // Preserve the existing [batch, sequence, channels] LayerNorm interface.
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
  const int64_t batch = input->Dims()[0], sequence = input->Dims()[1],
                channels = input->Dims()[2];
  CHECK_LE(channels, weight->Dims()[0]);
  CHECK_LE(channels, bias->Dims()[0]);
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{batch, sequence},
                                       DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(mean->Dims(), DataType::kFLOAT32);
  if (!batch || !sequence) return {output, mean, rstd};
  if (!channels) {
    mean->Fill(std::numeric_limits<float>::quiet_NaN());
    rstd->Fill(std::numeric_limits<float>::quiet_NaN());
    return {output, mean, rstd};
  }
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *bias_data = static_cast<const float *>(bias->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  auto *means = static_cast<float *>(mean->DataPtr());
  auto *rstds = static_cast<float *>(rstd->DataPtr());
  const auto &strides = input->Strides();
  const auto weight_stride = weight->Strides()[0],
             bias_stride = bias->Strides()[0];
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < sequence; ++t) {
      const auto row = b * sequence + t;
      const auto offset = b * strides[0] + t * strides[1];
      float m = 0.0f;
      for (int64_t i = 0; i < channels; ++i) m += x[offset + i * strides[2]];
      m /= channels;
      float variance = 0.0f;
      for (int64_t i = 0; i < channels; ++i) {
        const float centered = x[offset + i * strides[2]] - m;
        variance += centered * centered;
      }
      variance /= channels;
      const float s = 1.0f / std::sqrt(variance + eps);
      for (int64_t i = 0; i < channels; ++i) {
        const float normalized = (x[offset + i * strides[2]] - m) * s;
        y[row * channels + i] =
            normalized * w[i * weight_stride] + bias_data[i * bias_stride];
      }
      means[row] = m;
      rstds[row] = s;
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
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);
  const int64_t batch = input->Dims()[0], sequence = input->Dims()[1],
                channels = input->Dims()[2];
  CHECK_LE(channels, weight->Dims()[0]);
  CHECK_LE(channels, bias->Dims()[0]);
  CHECK(grad_output->Dims() == input->Dims());
  CHECK(mean->Dims() == (std::vector<int64_t>{batch, sequence}));
  CHECK(rstd->Dims() == mean->Dims());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);
  grad_weight->Fill(0.0f);
  grad_bias->Fill(0.0f);
  if (!input->NumElements()) return {grad_input, grad_weight, grad_bias};
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *gradient = static_cast<const float *>(grad_output->DataPtr());
  const auto *means = static_cast<const float *>(mean->DataPtr());
  const auto *rstds = static_cast<const float *>(rstd->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
  auto *dw = static_cast<float *>(grad_weight->DataPtr());
  auto *db = static_cast<float *>(grad_bias->DataPtr());
  const auto &xs = input->Strides(), &gs = grad_output->Strides();
  const auto &ms = mean->Strides(), &rs = rstd->Strides();
  const auto ws = weight->Strides()[0];
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < sequence; ++t) {
      const auto row = b * sequence + t;
      const auto x_offset = b * xs[0] + t * xs[1],
                 g_offset = b * gs[0] + t * gs[1];
      const float m = means[b * ms[0] + t * ms[1]],
                  s = rstds[b * rs[0] + t * rs[1]];
      float dnorm_mean = 0.0f, dnorm_norm_mean = 0.0f;
      for (int64_t i = 0; i < channels; ++i) {
        const float normalized = (x[x_offset + i * xs[2]] - m) * s;
        const float dnorm = w[i * ws] * gradient[g_offset + i * gs[2]];
        dnorm_mean += dnorm;
        dnorm_norm_mean += dnorm * normalized;
      }
      dnorm_mean /= channels;
      dnorm_norm_mean /= channels;
      for (int64_t i = 0; i < channels; ++i) {
        const float normalized = (x[x_offset + i * xs[2]] - m) * s;
        const float g = gradient[g_offset + i * gs[2]];
        const float dnorm = w[i * ws] * g;
        db[i] += g;
        dw[i] += normalized * g;
        dx[row * channels + i] =
            (dnorm - dnorm_mean - normalized * dnorm_norm_mean) * s;
      }
    }
  }
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
