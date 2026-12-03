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

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool use_batch_stats, bool update_running_stats,
                   float momentum, float eps) {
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
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32);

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
  float *sm_ptr = static_cast<float *>(save_mean->DataPtr());
  float *si_ptr = static_cast<float *>(save_invstd->DataPtr());

  if (update_running_stats && num_batches_tracked != nullptr) {
    *static_cast<int64_t *>(num_batches_tracked->DataPtr()) += 1;
  }

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    float mean_val = 0.0f;
    float invstd_val = 0.0f;

    if (use_batch_stats) {
      double sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x_ptr + (ni * c + ch) * hw;
        for (int64_t idx = 0; idx < hw; ++idx) {
          sum += static_cast<double>(x_nc[idx]);
        }
      }
      const double mean_d = sum / static_cast<double>(m);

      double sq_sum = 0.0;
      for (int64_t ni = 0; ni < n; ++ni) {
        const float *x_nc = x_ptr + (ni * c + ch) * hw;
        for (int64_t idx = 0; idx < hw; ++idx) {
          const double diff = static_cast<double>(x_nc[idx]) - mean_d;
          sq_sum += diff * diff;
        }
      }
      const double var_biased = sq_sum / static_cast<double>(m);
      mean_val = static_cast<float>(mean_d);
      invstd_val = static_cast<float>(
          1.0 / std::sqrt(var_biased + static_cast<double>(eps)));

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
      invstd_val = 1.0f / std::sqrt(rv_ptr[ch] + eps);
    }

    sm_ptr[ch] = mean_val;
    si_ptr[ch] = invstd_val;

    const float gamma = w_ptr != nullptr ? w_ptr[ch] : 1.0f;
    const float beta = b_ptr != nullptr ? b_ptr[ch] : 0.0f;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x_ptr + (ni * c + ch) * hw;
      float *y_nc = y_ptr + (ni * c + ch) * hw;
      for (int64_t idx = 0; idx < hw; ++idx) {
        y_nc[idx] = (x_nc[idx] - mean_val) * invstd_val * gamma + beta;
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
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    bool use_batch_stats) {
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
  const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *si_ptr = static_cast<const float *>(save_invstd->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());
  float *dw_ptr = grad_weight != nullptr
                      ? static_cast<float *>(grad_weight->DataPtr())
                      : nullptr;
  float *db_ptr = grad_bias != nullptr
                      ? static_cast<float *>(grad_bias->DataPtr())
                      : nullptr;

#pragma omp parallel for
  for (int64_t ch = 0; ch < c; ++ch) {
    const double mean_d = static_cast<double>(sm_ptr[ch]);
    const double invstd_d = static_cast<double>(si_ptr[ch]);
    const double gamma_d =
        w_ptr != nullptr ? static_cast<double>(w_ptr[ch]) : 1.0;

    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *x_nc = x_ptr + (ni * c + ch) * hw;
      const float *dy_nc = dy_ptr + (ni * c + ch) * hw;
      for (int64_t idx = 0; idx < hw; ++idx) {
        const double dy = static_cast<double>(dy_nc[idx]);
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
        const double dy = static_cast<double>(dy_nc[idx]);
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

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCHNORM2D_KERNEL
