#include <stdint.h>

#include <cmath>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(input, "CPU BatchNorm2dForward");
  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t m = n * hw;

  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32);

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *gamma =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *beta =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *r_mean =
      running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
  float *r_var =
      running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
  float *y = static_cast<float *>(output->DataPtr());
  float *s_mean = static_cast<float *>(save_mean->DataPtr());
  float *s_invstd = static_cast<float *>(save_invstd->DataPtr());

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    float mean_val = 0.0f;
    float invstd_val = 0.0f;

    if (training) {
      double sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x + (ni * c + ch) * hw;
        for (int64_t s = 0; s < hw; ++s) {
          sum += static_cast<double>(x_nc[s]);
        }
      }
      const double mean_d = sum / static_cast<double>(m);
      double var_sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x + (ni * c + ch) * hw;
        for (int64_t s = 0; s < hw; ++s) {
          const double diff = static_cast<double>(x_nc[s]) - mean_d;
          var_sum += diff * diff;
        }
      }
      const double biased_var = var_sum / static_cast<double>(m);
      mean_val = static_cast<float>(mean_d);
      invstd_val = static_cast<float>(
          1.0 / std::sqrt(biased_var + static_cast<double>(eps)));

      if (r_mean != nullptr && r_var != nullptr) {
        const double unbiased_var =
            m > 1 ? var_sum / static_cast<double>(m - 1) : 0.0;
        r_mean[ch] = (1.0f - momentum) * r_mean[ch] + momentum * mean_val;
        r_var[ch] = (1.0f - momentum) * r_var[ch] +
                    momentum * static_cast<float>(unbiased_var);
      }
    } else {
      CHECK(r_mean != nullptr && r_var != nullptr)
          << "BatchNorm2d eval mode requires running_mean and running_var";
      mean_val = r_mean[ch];
      invstd_val = 1.0f / std::sqrt(r_var[ch] + eps);
    }

    s_mean[ch] = mean_val;
    s_invstd[ch] = invstd_val;

    const float g = gamma != nullptr ? gamma[ch] : 1.0f;
    const float b = beta != nullptr ? beta[ch] : 0.0f;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x + (ni * c + ch) * hw;
      float *y_nc = y + (ni * c + ch) * hw;
      for (int64_t s = 0; s < hw; ++s) {
        y_nc[s] = (x_nc[s] - mean_val) * invstd_val * g + b;
      }
    }
  }

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(input, "CPU BatchNorm2dBackward");
  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t m = n * hw;

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  std::shared_ptr<Tensor> grad_weight =
      weight ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                        DataType::kFLOAT32)
             : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      weight ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                        DataType::kFLOAT32)
             : nullptr;

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *gamma =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *invstd_ptr = static_cast<const float *>(save_invstd->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  float *dgamma =
      grad_weight ? static_cast<float *>(grad_weight->DataPtr()) : nullptr;
  float *dbeta =
      grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr;

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    const double mean_val = static_cast<double>(mean_ptr[ch]);
    const double invstd_val = static_cast<double>(invstd_ptr[ch]);
    const double g = gamma != nullptr ? static_cast<double>(gamma[ch]) : 1.0;

    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *dy_nc = dy + (ni * c + ch) * hw;
      const float *x_nc = x + (ni * c + ch) * hw;
      for (int64_t s = 0; s < hw; ++s) {
        const double dy_v = static_cast<double>(dy_nc[s]);
        const double xhat =
            (static_cast<double>(x_nc[s]) - mean_val) * invstd_val;
        sum_dy += dy_v;
        sum_dy_xhat += dy_v * xhat;
      }
    }

    if (dgamma != nullptr) {
      dgamma[ch] = static_cast<float>(sum_dy_xhat);
    }
    if (dbeta != nullptr) {
      dbeta[ch] = static_cast<float>(sum_dy);
    }

    const double scale = g * invstd_val;
    if (training) {
      const double inv_m = 1.0 / static_cast<double>(m);
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *dy_nc = dy + (ni * c + ch) * hw;
        const float *x_nc = x + (ni * c + ch) * hw;
        float *dx_nc = dx + (ni * c + ch) * hw;
        for (int64_t s = 0; s < hw; ++s) {
          const double xhat =
              (static_cast<double>(x_nc[s]) - mean_val) * invstd_val;
          dx_nc[s] = static_cast<float>(scale * (static_cast<double>(dy_nc[s]) -
                                                 sum_dy * inv_m -
                                                 xhat * sum_dy_xhat * inv_m));
        }
      }
    } else {
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *dy_nc = dy + (ni * c + ch) * hw;
        float *dx_nc = dx + (ni * c + ch) * hw;
        for (int64_t s = 0; s < hw; ++s) {
          dx_nc[s] = static_cast<float>(scale * static_cast<double>(dy_nc[s]));
        }
      }
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var, bool training,
                      float momentum, float eps, int act_type) {
  auto [output, save_mean, save_invstd] = BatchNorm2dForward(
      input, weight, bias, running_mean, running_var, training, momentum, eps);
  if (act_type == 1 || act_type == 2) {
    float *y = static_cast<float *>(output->DataPtr());
    const int64_t numel = static_cast<int64_t>(output->NumElements());
#pragma omp parallel for
    for (int64_t i = 0; i < numel; ++i) {
      float v = y[i];
      if (act_type == 1) {
        y[i] = v > 0.0f ? v : 0.0f;
      } else {
        y[i] = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
      }
    }
  }
  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActBackward(const std::shared_ptr<Tensor> &grad_output,
                       const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &save_mean,
                       const std::shared_ptr<Tensor> &save_invstd,
                       bool training, int act_type) {
  if (act_type == 0) {
    return BatchNorm2dBackward(grad_output, input, weight, save_mean,
                               save_invstd, training);
  }
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(input, "CPU BatchNorm2dActBackward");
  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;

  auto masked_dy =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *gamma =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *beta =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  const float *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *invstd_ptr = static_cast<const float *>(save_invstd->DataPtr());
  float *mdy = static_cast<float *>(masked_dy->DataPtr());

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    const float mean_val = mean_ptr[ch];
    const float invstd_val = invstd_ptr[ch];
    const float g = gamma != nullptr ? gamma[ch] : 1.0f;
    const float b = beta != nullptr ? beta[ch] : 0.0f;
    for (int64_t ni = 0; ni < n; ++ni) {
      const int64_t base = (ni * c + ch) * hw;
      for (int64_t s = 0; s < hw; ++s) {
        const float bn_v = (x[base + s] - mean_val) * invstd_val * g + b;
        const bool keep =
            (act_type == 1) ? (bn_v > 0.0f) : (bn_v > 0.0f && bn_v < 6.0f);
        mdy[base + s] = keep ? dy[base + s] : 0.0f;
      }
    }
  }
  return BatchNorm2dBackward(masked_dy, input, weight, save_mean, save_invstd,
                             training);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dActForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dActBackward)

#undef REGISTER_CPU_BATCHNORM_KERNEL
