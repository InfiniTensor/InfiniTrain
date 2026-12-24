#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, bool use_batch_stats,
    bool update_running_stats, float momentum_factor, float eps) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t count = batch * spatial;

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                            DataType::kFLOAT32);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32);

  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const auto *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *y = static_cast<float *>(output->DataPtr());
  auto *mean_ptr = static_cast<float *>(save_mean->DataPtr());
  auto *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());
  auto *rm_ptr =
      running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
  auto *rv_ptr =
      running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;

  for (int64_t c = 0; c < channels; ++c) {
    double mean_val = 0.0;
    double invstd_val = 1.0;
    if (use_batch_stats) {
      CHECK_GT(count, 1);
      double sum = 0.0;
      for (int64_t n = 0; n < batch; ++n) {
        const float *row = x + (n * channels + c) * spatial;
        for (int64_t s = 0; s < spatial; ++s) {
          sum += static_cast<double>(row[s]);
        }
      }
      mean_val = sum / static_cast<double>(count);
      double var_sum = 0.0;
      for (int64_t n = 0; n < batch; ++n) {
        const float *row = x + (n * channels + c) * spatial;
        for (int64_t s = 0; s < spatial; ++s) {
          const double diff = static_cast<double>(row[s]) - mean_val;
          var_sum += diff * diff;
        }
      }
      const double var_val = var_sum / static_cast<double>(count);
      invstd_val = 1.0 / std::sqrt(var_val + static_cast<double>(eps));
      if (update_running_stats && rm_ptr && rv_ptr) {
        const double factor = static_cast<double>(momentum_factor);
        const double unbiased = var_sum / static_cast<double>(count - 1);
        rm_ptr[c] =
            static_cast<float>((1.0 - factor) * static_cast<double>(rm_ptr[c]) +
                               factor * mean_val);
        rv_ptr[c] =
            static_cast<float>((1.0 - factor) * static_cast<double>(rv_ptr[c]) +
                               factor * unbiased);
      }
    } else {
      CHECK(rm_ptr && rv_ptr);
      mean_val = static_cast<double>(rm_ptr[c]);
      invstd_val = 1.0 / std::sqrt(static_cast<double>(rv_ptr[c]) +
                                   static_cast<double>(eps));
    }
    mean_ptr[c] = static_cast<float>(mean_val);
    invstd_ptr[c] = static_cast<float>(invstd_val);

    const float mean_f = mean_ptr[c];
    const float invstd_f = invstd_ptr[c];
    const float w_f = w ? w[c] : 1.0f;
    const float b_f = b ? b[c] : 0.0f;
    for (int64_t n = 0; n < batch; ++n) {
      const float *src = x + (n * channels + c) * spatial;
      float *dst = y + (n * channels + c) * spatial;
      for (int64_t s = 0; s < spatial; ++s) {
        dst[s] = (src[s] - mean_f) * invstd_f * w_f + b_f;
      }
    }
  }

  if (update_running_stats && num_batches_tracked) {
    auto *tracked = static_cast<int64_t *>(num_batches_tracked->DataPtr());
    tracked[0] += 1;
  }

  return {output, save_mean, save_invstd};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool use_batch_stats,
    std::array<bool, 3> requested) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t count = batch * spatial;

  std::vector<std::shared_ptr<Tensor>> result(3);
  std::shared_ptr<Tensor> grad_input =
      requested[0] ? std::make_shared<Tensor>(dims, DataType::kFLOAT32)
                   : nullptr;
  std::shared_ptr<Tensor> grad_weight =
      requested[1] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32)
                   : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      requested[2] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32)
                   : nullptr;

  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const auto *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
  const auto *invstd_ptr = static_cast<const float *>(save_invstd->DataPtr());
  auto *dx = grad_input ? static_cast<float *>(grad_input->DataPtr()) : nullptr;
  auto *dw =
      grad_weight ? static_cast<float *>(grad_weight->DataPtr()) : nullptr;
  auto *db = grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr;

  for (int64_t c = 0; c < channels; ++c) {
    const double mean_c = static_cast<double>(mean_ptr[c]);
    const double invstd_c = static_cast<double>(invstd_ptr[c]);
    const double w_c = w ? static_cast<double>(w[c]) : 1.0;

    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    if (requested[1] || requested[2] || (requested[0] && use_batch_stats)) {
      for (int64_t n = 0; n < batch; ++n) {
        const float *dy_row = dy + (n * channels + c) * spatial;
        const float *x_row = x + (n * channels + c) * spatial;
        for (int64_t s = 0; s < spatial; ++s) {
          const double g = static_cast<double>(dy_row[s]);
          sum_dy += g;
          sum_dy_xhat +=
              g * (static_cast<double>(x_row[s]) - mean_c) * invstd_c;
        }
      }
    }
    if (dw) {
      dw[c] = static_cast<float>(sum_dy_xhat);
    }
    if (db) {
      db[c] = static_cast<float>(sum_dy);
    }
    if (dx) {
      const double inv_m = 1.0 / static_cast<double>(count);
      const double scale = w_c * invstd_c;
      const double mean_dy = sum_dy * inv_m;
      const double mean_dy_xhat = sum_dy_xhat * inv_m;
      for (int64_t n = 0; n < batch; ++n) {
        const float *dy_row = dy + (n * channels + c) * spatial;
        const float *x_row = x + (n * channels + c) * spatial;
        float *dx_row = dx + (n * channels + c) * spatial;
        if (use_batch_stats) {
          for (int64_t s = 0; s < spatial; ++s) {
            const double xhat =
                (static_cast<double>(x_row[s]) - mean_c) * invstd_c;
            dx_row[s] =
                static_cast<float>(scale * (static_cast<double>(dy_row[s]) -
                                            mean_dy - xhat * mean_dy_xhat));
          }
        } else {
          for (int64_t s = 0; s < spatial; ++s) {
            dx_row[s] =
                static_cast<float>(static_cast<double>(dy_row[s]) * scale);
          }
        }
      }
    }
  }

  result[0] = grad_input;
  result[1] = grad_weight;
  result[2] = grad_bias;
  return result;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNorm2dForward,
                infini_train::kernels::cpu::BatchNorm2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNorm2dBackward,
                infini_train::kernels::cpu::BatchNorm2dBackward)
