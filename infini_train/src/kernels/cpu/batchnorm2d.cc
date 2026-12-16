#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

// Above this ratio centering can lose more than four bits to cancellation.
constexpr double kMaxOffsetInStdDevs = 16.0;

// The activation derivative must use the same rounding as the forward pass.
// Center in double when the offset could erase small differences in FP32.
struct ChannelAffine {
  double mean;
  double invstd;
  float gamma;
  float beta;
  float scale;
  float shift;

  ChannelAffine(double mean_value, double invstd_value, float gamma_value,
                float beta_value)
      : mean(mean_value),
        invstd(invstd_value),
        gamma(gamma_value),
        beta(beta_value),
        scale(static_cast<float>(invstd_value) * gamma_value),
        shift(std::fma(-static_cast<float>(mean_value), scale, beta_value)) {}

  float Apply(float x) const {
    if (std::abs(mean * invstd) > kMaxOffsetInStdDevs ||
        !std::isfinite(scale) || !std::isfinite(shift)) {
      return static_cast<float>((x - mean) * invstd * gamma + beta);
    }
    return std::fma(x, scale, shift);
  }
};

inline float ApplyCpuActForward(float y, int activation) {
  if (activation == 1) {
    return y > 0.0f ? y : 0.0f;
  }
  if (activation == 2) {
    return y <= 0.0f ? 0.0f : (y >= 6.0f ? 6.0f : y);
  }
  return y;
}

inline double MaskCpuActBackward(double dy, float y_bn, int activation) {
  if (activation == 1) {
    return y_bn > 0.0f ? dy : 0.0;
  }
  if (activation == 2) {
    return (y_bn > 0.0f && y_bn < 6.0f) ? dy : 0.0;
  }
  return dy;
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var,
                      const std::shared_ptr<Tensor> &num_batches_tracked,
                      bool use_batch_stats, bool update_running_stats,
                      float momentum, double eps, int activation) {
  const auto input_dtype = input->Dtype();
  CHECK(input_dtype == DataType::kFLOAT32 ||
        input_dtype == DataType::kFLOAT16 || input_dtype == DataType::kBFLOAT16)
      << "CPU BatchNorm2dForward expects floating-point input";
  auto input_fp32 =
      input_dtype == DataType::kFLOAT32
          ? input
          : std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input_fp32, "BatchNorm2d");
  const int64_t n = in_shape.n;
  const int64_t c = in_shape.c;
  const int64_t hw = in_shape.h * in_shape.w;
  const int64_t m = n * hw;

  if (weight != nullptr) {
    CHECK_EQ(static_cast<int>(weight->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
    CHECK_EQ(weight->Dims().size(), 1U);
    CHECK_EQ(weight->Dims()[0], c);
  }
  if (bias != nullptr) {
    CHECK_EQ(static_cast<int>(bias->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
    CHECK_EQ(bias->Dims().size(), 1U);
    CHECK_EQ(bias->Dims()[0], c);
  }
  if (!use_batch_stats || update_running_stats) {
    CHECK(running_mean != nullptr && running_var != nullptr)
        << "BatchNorm2d requires running_mean and running_var buffers";
    CHECK_EQ(static_cast<int>(running_mean->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
    CHECK_EQ(static_cast<int>(running_var->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
    CHECK_EQ(running_mean->Dims().size(), 1U);
    CHECK_EQ(running_mean->Dims()[0], c);
    CHECK_EQ(running_var->Dims().size(), 1U);
    CHECK_EQ(running_var->Dims()[0], c);
  }
  if (update_running_stats && num_batches_tracked != nullptr) {
    CHECK_EQ(static_cast<int>(num_batches_tracked->Dtype()),
             static_cast<int>(DataType::kINT64));
  }

  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  // Rounding the mean before centering can erase the spread of adjacent
  // floats. Keep the reduction precision in the private backward context.
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT64);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT64);

  const float *x_ptr = static_cast<const float *>(input_fp32->DataPtr());
  const float *w_ptr = weight != nullptr
                           ? static_cast<const float *>(weight->DataPtr())
                           : nullptr;
  const float *b_ptr =
      bias != nullptr ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *rm_ptr = running_mean != nullptr
                      ? static_cast<float *>(running_mean->DataPtr())
                      : nullptr;
  float *rv_ptr = running_var != nullptr
                      ? static_cast<float *>(running_var->DataPtr())
                      : nullptr;
  float *y_ptr = static_cast<float *>(output->DataPtr());
  double *sm_ptr = static_cast<double *>(save_mean->DataPtr());
  double *si_ptr = static_cast<double *>(save_invstd->DataPtr());

  if (update_running_stats && num_batches_tracked != nullptr) {
    *static_cast<int64_t *>(num_batches_tracked->DataPtr()) += 1;
  }

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    double mean_val = 0.0;
    double invstd_val = 0.0;

    if (use_batch_stats) {
      double sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x_ptr + (ni * c + ch) * hw;
        for (int64_t idx = 0; idx < hw; ++idx) {
          sum += static_cast<double>(x_nc[idx]);
        }
      }
      const double mean_d = sum / static_cast<double>(m);
      const float mean_f = static_cast<float>(mean_d);
      double sq_sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x_ptr + (ni * c + ch) * hw;
        for (int64_t idx = 0; idx < hw; ++idx) {
          const float diff = x_nc[idx] - mean_f;
          sq_sum += diff * diff;
        }
      }
      const float variance = static_cast<float>(sq_sum) / static_cast<float>(m);
      mean_val = mean_f;
      invstd_val = static_cast<float>(1.0 / std::sqrt(variance + eps));
      if (std::abs(mean_val * invstd_val) > kMaxOffsetInStdDevs ||
          !std::isfinite(variance) || !std::isfinite(invstd_val)) {
        mean_val = mean_d;
        sq_sum = 0.0;
        for (int64_t ni = 0; ni < n; ++ni) {
          const float *row = x_ptr + (ni * c + ch) * hw;
          for (int64_t idx = 0; idx < hw; ++idx) {
            const double diff = row[idx] - mean_d;
            sq_sum += diff * diff;
          }
        }
        invstd_val = 1.0 / std::sqrt(sq_sum / static_cast<double>(m) + eps);
      }

      if (update_running_stats) {
        const double var_unbiased =
            m > 1 ? sq_sum / static_cast<double>(m - 1) : 0.0;
        const double mom = static_cast<double>(momentum);
        rm_ptr[ch] = static_cast<float>(
            (1.0 - mom) * static_cast<double>(rm_ptr[ch]) + mom * mean_d);
        rv_ptr[ch] = static_cast<float>(
            (1.0 - mom) * static_cast<double>(rv_ptr[ch]) + mom * var_unbiased);
      }
    } else {
      mean_val = rm_ptr[ch];
      invstd_val = 1.0 / std::sqrt(rv_ptr[ch] + eps);
    }

    sm_ptr[ch] = mean_val;
    si_ptr[ch] = invstd_val;

    const float gamma = w_ptr != nullptr ? w_ptr[ch] : 1.0f;
    const float beta = b_ptr != nullptr ? b_ptr[ch] : 0.0f;
    const ChannelAffine affine{mean_val, invstd_val, gamma, beta};
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x_ptr + (ni * c + ch) * hw;
      float *y_nc = y_ptr + (ni * c + ch) * hw;
      for (int64_t idx = 0; idx < hw; ++idx) {
        const float y_bn = affine.Apply(x_nc[idx]);
        y_nc[idx] = ApplyCpuActForward(y_bn, activation);
      }
    }
  }

  if (input_dtype != DataType::kFLOAT32) {
    output = std::make_shared<Tensor>(output->To(input_dtype));
  }
  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool use_batch_stats, bool update_running_stats,
                   float momentum, double eps) {
  return BatchNorm2dActForward(input, weight, bias, running_mean, running_var,
                               num_batches_tracked, use_batch_stats,
                               update_running_stats, momentum, eps,
                               /*activation=*/0);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActBackward(const std::shared_ptr<Tensor> &grad_output,
                       const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &save_mean,
                       const std::shared_ptr<Tensor> &save_invstd,
                       bool use_batch_stats, int activation) {
  const auto input_dtype = input->Dtype();
  CHECK(input_dtype == DataType::kFLOAT32 ||
        input_dtype == DataType::kFLOAT16 || input_dtype == DataType::kBFLOAT16)
      << "CPU BatchNorm2dBackward expects floating-point input";
  auto input_fp32 =
      input_dtype == DataType::kFLOAT32
          ? input
          : std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
  auto grad_out_fp32 =
      grad_output->Dtype() == DataType::kFLOAT32
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input_fp32, "BatchNorm2dBackward");
  CHECK(grad_out_fp32->Dims() == input_fp32->Dims())
      << "BatchNorm2dBackward: grad_output and input shapes must match";

  const int64_t n = in_shape.n;
  const int64_t c = in_shape.c;
  const int64_t hw = in_shape.h * in_shape.w;
  const int64_t m = n * hw;

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  std::shared_ptr<Tensor> grad_weight =
      weight != nullptr
          ? std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32)
          : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      weight != nullptr ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                   DataType::kFLOAT32)
                        : nullptr;

  const float *dy_ptr = static_cast<const float *>(grad_out_fp32->DataPtr());
  const float *x_ptr = static_cast<const float *>(input_fp32->DataPtr());
  const float *w_ptr = weight != nullptr
                           ? static_cast<const float *>(weight->DataPtr())
                           : nullptr;
  const float *b_ptr =
      bias != nullptr ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  CHECK(save_mean->Dtype() == DataType::kFLOAT64 &&
        save_invstd->Dtype() == DataType::kFLOAT64);
  const double *sm_ptr = static_cast<const double *>(save_mean->DataPtr());
  const double *si_ptr = static_cast<const double *>(save_invstd->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());
  float *dw_ptr = grad_weight != nullptr
                      ? static_cast<float *>(grad_weight->DataPtr())
                      : nullptr;
  float *db_ptr = grad_bias != nullptr
                      ? static_cast<float *>(grad_bias->DataPtr())
                      : nullptr;

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    const double mean_d = sm_ptr[ch];
    const double invstd_d = si_ptr[ch];
    const double gamma_d = w_ptr != nullptr ? w_ptr[ch] : 1.0f;
    const float beta_f = b_ptr != nullptr ? b_ptr[ch] : 0.0f;
    const ChannelAffine affine{mean_d, invstd_d, static_cast<float>(gamma_d),
                               beta_f};

#ifdef USE_ONEDNN_VISION
    // Keep each image's vector reduction in FP32, then combine images in
    // FP64. Preserve the centered FP64 path for large offsets and tails.
    constexpr int kLanes = 8;
    if (use_batch_stats && input_dtype == DataType::kFLOAT32 &&
        hw % kLanes == 0 &&
        std::abs(mean_d * invstd_d) <= kMaxOffsetInStdDevs &&
        std::isfinite(affine.scale) && std::isfinite(affine.shift)) {
      const float mean = static_cast<float>(mean_d);
      const float invstd = static_cast<float>(invstd_d);
      double sum = 0.0;
      double dot = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const int64_t base = (ni * c + ch) * hw;
        float sums[kLanes] = {};
        float dots[kLanes] = {};
        for (int64_t j = 0; j < hw; j += kLanes) {
          for (int lane = 0; lane < kLanes; ++lane) {
            const int64_t k = base + j + lane;
            float dy = dy_ptr[k];
            if (activation != 0) {
              dy = static_cast<float>(
                  MaskCpuActBackward(dy, affine.Apply(x_ptr[k]), activation));
            }
            dx_ptr[k] = dy;
            sums[lane] += dy;
            dots[lane] = std::fma(x_ptr[k] - mean, dy, dots[lane]);
          }
        }
        for (int stride = kLanes / 2; stride > 0; stride /= 2) {
          for (int j = 0; j < stride; ++j) {
            sums[j] += sums[j + stride];
            dots[j] += dots[j + stride];
          }
        }
        sum += sums[0];
        dot += dots[0];
      }
      if (dw_ptr) dw_ptr[ch] = static_cast<float>(dot * invstd);
      if (db_ptr) db_ptr[ch] = static_cast<float>(sum);
      const float avg = static_cast<float>(sum / m);
      const float projection = static_cast<float>(dot) * invstd * invstd / m;
      for (int64_t ni = 0; ni < n; ++ni) {
        const int64_t base = (ni * c + ch) * hw;
        for (int64_t j = 0; j < hw; ++j) {
          const int64_t k = base + j;
          dx_ptr[k] = std::fma(mean - x_ptr[k], projection, dx_ptr[k] - avg) *
                      invstd * affine.gamma;
        }
      }
      continue;
    }
#endif

    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x_ptr + (ni * c + ch) * hw;
      const float *dy_nc = dy_ptr + (ni * c + ch) * hw;
      for (int64_t idx = 0; idx < hw; ++idx) {
        double dy = static_cast<double>(dy_nc[idx]);
        if (activation != 0) {
          const float y_bn = affine.Apply(x_nc[idx]);
          dy = MaskCpuActBackward(dy, y_bn, activation);
        }
        const double xhat =
            (static_cast<double>(x_nc[idx]) - mean_d) * invstd_d;
        sum_dy += dy;
        sum_dy_xhat += dy * xhat;
      }
    }

    if (dw_ptr != nullptr) {
      dw_ptr[ch] = static_cast<float>(sum_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[ch] = static_cast<float>(sum_dy);
    }

    const double inv_m = 1.0 / static_cast<double>(m);
    const double scale = gamma_d * invstd_d;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x_ptr + (ni * c + ch) * hw;
      const float *dy_nc = dy_ptr + (ni * c + ch) * hw;
      float *dx_nc = dx_ptr + (ni * c + ch) * hw;
      for (int64_t idx = 0; idx < hw; ++idx) {
        double dy = static_cast<double>(dy_nc[idx]);
        if (activation != 0) {
          const float y_bn = affine.Apply(x_nc[idx]);
          dy = MaskCpuActBackward(dy, y_bn, activation);
        }
        if (use_batch_stats) {
          const double xhat =
              (static_cast<double>(x_nc[idx]) - mean_d) * invstd_d;
          dx_nc[idx] = static_cast<float>(
              scale * (dy - sum_dy * inv_m - xhat * sum_dy_xhat * inv_m));
        } else {
          dx_nc[idx] = static_cast<float>(dy * scale);
        }
      }
    }
  }

  if (input_dtype != DataType::kFLOAT32) {
    grad_input = std::make_shared<Tensor>(grad_input->To(input_dtype));
  }
  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    bool use_batch_stats) {
  return BatchNorm2dActBackward(grad_output, input, weight, /*bias=*/nullptr,
                                save_mean, save_invstd, use_batch_stats,
                                /*activation=*/0);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dActForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dActBackward)

#undef REGISTER_CPU_BATCHNORM2D_KERNEL
