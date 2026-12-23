#include <stdint.h>

#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Result = std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                          std::shared_ptr<Tensor>>;
}  // namespace

Result BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias,
                          const std::shared_ptr<Tensor> &running_mean,
                          const std::shared_ptr<Tensor> &running_var,
                          const std::shared_ptr<Tensor> &count, float eps,
                          float momentum, bool training) {
  const auto &dims = input->Dims();
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t samples = dims[0] * spatial;
  auto output =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, input->GetDevice());
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                       DataType::kFLOAT32, input->GetDevice());
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                       DataType::kFLOAT32, input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *b = static_cast<const float *>(bias->DataPtr());
  auto *running_m = static_cast<float *>(running_mean->DataPtr());
  auto *running_v = static_cast<float *>(running_var->DataPtr());
  auto *means = static_cast<float *>(mean->DataPtr());
  auto *rstds = static_cast<float *>(rstd->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());

  for (int64_t c = 0; c < channels; ++c) {
    double channel_mean = running_m[c];
    double channel_var = running_v[c];
    if (training) {
      double sum = 0.0;
      for (int64_t k = 0; k < samples; ++k) {
        const int64_t offset =
            (k / spatial * channels + c) * spatial + k % spatial;
        sum += x[offset];
      }
      channel_mean = sum / samples;
      double sum_squared_deviation = 0.0;
      for (int64_t k = 0; k < samples; ++k) {
        const int64_t offset =
            (k / spatial * channels + c) * spatial + k % spatial;
        const double delta = x[offset] - channel_mean;
        sum_squared_deviation += delta * delta;
      }
      channel_var = sum_squared_deviation / samples;
      running_m[c] = static_cast<float>((1.0 - momentum) * running_m[c] +
                                        momentum * channel_mean);
      running_v[c] =
          static_cast<float>((1.0 - momentum) * running_v[c] +
                             momentum * sum_squared_deviation / (samples - 1));
    }
    means[c] = static_cast<float>(channel_mean);
    rstds[c] = static_cast<float>(1.0 / std::sqrt(channel_var + eps));
    for (int64_t k = 0; k < samples; ++k) {
      const int64_t offset =
          (k / spatial * channels + c) * spatial + k % spatial;
      y[offset] = (x[offset] - means[c]) * rstds[c] * w[c] + b[c];
    }
  }
  if (training) {
    ++*static_cast<int64_t *>(count->DataPtr());
  }
  return {output, mean, rstd};
}

Result BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &weight,
                           const std::shared_ptr<Tensor> &mean,
                           const std::shared_ptr<Tensor> &rstd,
                           const std::shared_ptr<Tensor> &grad_output,
                           bool training) {
  const auto &dims = input->Dims();
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t samples = dims[0] * spatial;
  auto dx =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, input->GetDevice());
  auto dw = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     DataType::kFLOAT32, input->GetDevice());
  auto db = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     DataType::kFLOAT32, input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *means = static_cast<const float *>(mean->DataPtr());
  const auto *rstds = static_cast<const float *>(rstd->DataPtr());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  auto *grad_x = static_cast<float *>(dx->DataPtr());
  auto *grad_w = static_cast<float *>(dw->DataPtr());
  auto *grad_b = static_cast<float *>(db->DataPtr());

  for (int64_t c = 0; c < channels; ++c) {
    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    for (int64_t k = 0; k < samples; ++k) {
      const int64_t offset =
          (k / spatial * channels + c) * spatial + k % spatial;
      const float xhat = (x[offset] - means[c]) * rstds[c];
      sum_dy += dy[offset];
      sum_dy_xhat += dy[offset] * xhat;
    }
    grad_b[c] = static_cast<float>(sum_dy);
    grad_w[c] = static_cast<float>(sum_dy_xhat);
    for (int64_t k = 0; k < samples; ++k) {
      const int64_t offset =
          (k / spatial * channels + c) * spatial + k % spatial;
      const float xhat = (x[offset] - means[c]) * rstds[c];
      const double corrected = training ? dy[offset] - sum_dy / samples -
                                              xhat * sum_dy_xhat / samples
                                        : dy[offset];
      grad_x[offset] = static_cast<float>(corrected * w[c] * rstds[c]);
    }
  }
  return {dx, dw, db};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCH_NORM_2D_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCH_NORM_2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCH_NORM_2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCH_NORM_2D_KERNEL
