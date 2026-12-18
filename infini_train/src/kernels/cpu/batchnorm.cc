#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

template <typename T>
using StatT = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename T>
inline double ReadStatAsDouble(const Tensor &tensor, int64_t idx) {
  if (tensor.Dtype() == DataType::kFLOAT32) {
    return static_cast<double>(
        static_cast<const float *>(tensor.DataPtr())[idx]);
  }
  return static_cast<double>(static_cast<const T *>(tensor.DataPtr())[idx]);
}

template <typename T>
inline void WriteStatFromDouble(Tensor &tensor, int64_t idx, double value) {
  if (tensor.Dtype() == DataType::kFLOAT32) {
    static_cast<float *>(tensor.DataPtr())[idx] = static_cast<float>(value);
  } else {
    static_cast<T *>(tensor.DataPtr())[idx] = static_cast<T>(value);
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float momentum, float eps) {
  CHECK_EQ(input->Dims().size(), 4u);
  const int64_t n = input->Dims()[0];
  const int64_t c = input->Dims()[1];
  const int64_t h = input->Dims()[2];
  const int64_t w = input->Dims()[3];
  const int64_t hw = h * w;
  const int64_t m = n * hw;
  if (training) {
    CHECK_GT(m, 1);
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr);
  }
  if (num_batches_tracked != nullptr) {
    CHECK(num_batches_tracked->GetDevice() == input->GetDevice());
    CHECK(num_batches_tracked->Dtype() == DataType::kINT64);
    CHECK_EQ(num_batches_tracked->NumElements(), 1u);
  }

  const DataType dtype = input->Dtype();
  if (weight != nullptr) {
    CHECK(weight->Dtype() == DataType::kFLOAT32 || weight->Dtype() == dtype);
  }
  if (bias != nullptr) {
    CHECK(bias->Dtype() == DataType::kFLOAT32 || bias->Dtype() == dtype);
    if (weight != nullptr) {
      CHECK(bias->Dtype() == weight->Dtype());
    }
  }
  const DataType stat_dtype =
      (dtype == DataType::kFLOAT64) ? DataType::kFLOAT64 : DataType::kFLOAT32;

  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  std::shared_ptr<Tensor> save_mean = nullptr;
  std::shared_ptr<Tensor> save_invstd = nullptr;
  if (training) {
    save_mean = std::make_shared<Tensor>(std::vector<int64_t>{c}, stat_dtype,
                                         input->GetDevice());
    save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{c}, stat_dtype,
                                           input->GetDevice());
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        auto *y_ptr = static_cast<T *>(output->DataPtr());
        auto *save_mean_ptr =
            save_mean ? static_cast<StatT<T> *>(save_mean->DataPtr()) : nullptr;
        auto *save_invstd_ptr =
            save_invstd ? static_cast<StatT<T> *>(save_invstd->DataPtr())
                        : nullptr;

        const double eps_d = static_cast<double>(eps);
        const double mom_d = static_cast<double>(momentum);

#pragma omp parallel for
        for (int64_t ch = 0; ch < c; ++ch) {
          double mean_d = 0.0;
          double invstd_d = 0.0;

          if (training) {
            // Two-pass FP64 accumulation avoids catastrophic cancellation.
            double sum = 0.0;
            for (int64_t batch = 0; batch < n; ++batch) {
              const T *x_nc = x_ptr + (batch * c + ch) * hw;
              for (int64_t i = 0; i < hw; ++i) {
                sum += static_cast<double>(x_nc[i]);
              }
            }
            mean_d = sum / static_cast<double>(m);

            double sq_diff_sum = 0.0;
            for (int64_t batch = 0; batch < n; ++batch) {
              const T *x_nc = x_ptr + (batch * c + ch) * hw;
              for (int64_t i = 0; i < hw; ++i) {
                const double diff = static_cast<double>(x_nc[i]) - mean_d;
                sq_diff_sum += diff * diff;
              }
            }
            // Match PyTorch: normalize with biased variance (1/M), but update
            // running_var EMA with Bessel-corrected unbiased variance
            // (1/(M-1)).
            const double var_biased = sq_diff_sum / static_cast<double>(m);
            invstd_d = 1.0 / std::sqrt(var_biased + eps_d);

            if (running_mean != nullptr && running_var != nullptr) {
              const double var_unbiased =
                  sq_diff_sum / static_cast<double>(m - 1);
              const double prev_mean = ReadStatAsDouble<T>(*running_mean, ch);
              const double prev_var = ReadStatAsDouble<T>(*running_var, ch);
              WriteStatFromDouble<T>(
                  *running_mean, ch,
                  (1.0 - mom_d) * prev_mean + mom_d * mean_d);
              WriteStatFromDouble<T>(
                  *running_var, ch,
                  (1.0 - mom_d) * prev_var + mom_d * var_unbiased);
            }
            save_mean_ptr[ch] = static_cast<StatT<T>>(mean_d);
            save_invstd_ptr[ch] = static_cast<StatT<T>>(invstd_d);
          } else {
            mean_d = ReadStatAsDouble<T>(*running_mean, ch);
            const double var_d = ReadStatAsDouble<T>(*running_var, ch);
            invstd_d = 1.0 / std::sqrt(var_d + eps_d);
          }

          const double gamma = weight ? ReadStatAsDouble<T>(*weight, ch) : 1.0;
          const double beta = bias ? ReadStatAsDouble<T>(*bias, ch) : 0.0;
          const double scale = gamma * invstd_d;
          for (int64_t batch = 0; batch < n; ++batch) {
            const int64_t base = (batch * c + ch) * hw;
            const T *x_nc = x_ptr + base;
            T *y_nc = y_ptr + base;
            for (int64_t i = 0; i < hw; ++i) {
              const double out_val =
                  (static_cast<double>(x_nc[i]) - mean_d) * scale + beta;
              y_nc[i] = static_cast<T>(out_val);
            }
          }
        }
      },
      "CPU BatchNorm2dForward");

  if (training && running_mean != nullptr && num_batches_tracked != nullptr) {
    *static_cast<int64_t *>(num_batches_tracked->DataPtr()) += 1;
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
                    const std::shared_ptr<Tensor> &running_mean,
                    const std::shared_ptr<Tensor> &running_var, bool training,
                    float eps, bool need_grad_input, bool need_grad_weight,
                    bool need_grad_bias) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  if (training) {
    CHECK(input != nullptr && save_mean != nullptr && save_invstd != nullptr);
    CHECK(grad_output->Dims() == input->Dims());
    CHECK(grad_output->Dtype() == input->Dtype());
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr);
    if (need_grad_weight) {
      CHECK(input != nullptr);
      CHECK(grad_output->Dims() == input->Dims());
      CHECK(grad_output->Dtype() == input->Dtype());
    }
  }
  const int64_t n = grad_output->Dims()[0];
  const int64_t c = grad_output->Dims()[1];
  const int64_t h = grad_output->Dims()[2];
  const int64_t w = grad_output->Dims()[3];
  const int64_t hw = h * w;
  const int64_t m = n * hw;

  const DataType dtype = grad_output->Dtype();
  const Device device = grad_output->GetDevice();
  std::shared_ptr<Tensor> grad_input =
      need_grad_input
          ? std::make_shared<Tensor>(grad_output->Dims(), dtype, device)
          : nullptr;
  const DataType weight_dtype = weight ? weight->Dtype() : dtype;
  if (weight != nullptr) {
    CHECK_EQ(weight->Dims().size(), 1u);
    CHECK_EQ(weight->Dims()[0], c);
    CHECK(weight_dtype == DataType::kFLOAT32 || weight_dtype == dtype);
  }
  std::shared_ptr<Tensor> grad_weight =
      need_grad_weight ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                  weight_dtype, device)
                       : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      need_grad_bias ? std::make_shared<Tensor>(std::vector<int64_t>{c},
                                                weight_dtype, device)
                     : nullptr;

  if (!need_grad_input && !need_grad_weight && !need_grad_bias) {
    return {grad_input, grad_weight, grad_bias};
  }

  const double eps_d = static_cast<double>(eps);

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        const auto *x_ptr =
            input ? static_cast<const T *>(input->DataPtr()) : nullptr;
        const auto *mean_ptr =
            save_mean ? static_cast<const StatT<T> *>(save_mean->DataPtr())
                      : nullptr;
        const auto *invstd_ptr =
            save_invstd ? static_cast<const StatT<T> *>(save_invstd->DataPtr())
                        : nullptr;
        auto *dx_ptr =
            grad_input ? static_cast<T *>(grad_input->DataPtr()) : nullptr;

#pragma omp parallel for
        for (int64_t ch = 0; ch < c; ++ch) {
          const double mean_d = training
                                    ? static_cast<double>(mean_ptr[ch])
                                    : ReadStatAsDouble<T>(*running_mean, ch);
          const double invstd_d =
              training ? static_cast<double>(invstd_ptr[ch])
                       : 1.0 / std::sqrt(ReadStatAsDouble<T>(*running_var, ch) +
                                         eps_d);
          const double gamma = weight ? ReadStatAsDouble<T>(*weight, ch) : 1.0;

          double sum_dy = 0.0;
          double sum_dy_xmu = 0.0;
          if (training || need_grad_weight) {
            for (int64_t batch = 0; batch < n; ++batch) {
              const int64_t base = (batch * c + ch) * hw;
              const T *dy_nc = dy_ptr + base;
              const T *x_nc = x_ptr + base;
              for (int64_t i = 0; i < hw; ++i) {
                const double dy = static_cast<double>(dy_nc[i]);
                sum_dy += dy;
                sum_dy_xmu += dy * (static_cast<double>(x_nc[i]) - mean_d);
              }
            }
          } else if (need_grad_bias) {
            for (int64_t batch = 0; batch < n; ++batch) {
              const T *dy_nc = dy_ptr + (batch * c + ch) * hw;
              for (int64_t i = 0; i < hw; ++i) {
                sum_dy += static_cast<double>(dy_nc[i]);
              }
            }
          }

          if (grad_weight != nullptr) {
            WriteStatFromDouble<T>(*grad_weight, ch, sum_dy_xmu * invstd_d);
          }
          if (grad_bias != nullptr) {
            WriteStatFromDouble<T>(*grad_bias, ch, sum_dy);
          }

          if (dx_ptr != nullptr) {
            const double w_invstd = gamma * invstd_d;
            if (training) {
              // Training backward differentiates through batch mean & variance:
              // dx = gamma * invstd * (dy - mean(dy) - (x - mu) * invstd^2 *
              //                        mean(dy * (x - mu))).
              const double inv_m = 1.0 / static_cast<double>(m);
              const double mean_dy = sum_dy * inv_m;
              const double dot_p = sum_dy_xmu * invstd_d * invstd_d * inv_m;
              for (int64_t batch = 0; batch < n; ++batch) {
                const int64_t base = (batch * c + ch) * hw;
                const T *dy_nc = dy_ptr + base;
                const T *x_nc = x_ptr + base;
                T *dx_nc = dx_ptr + base;
                for (int64_t i = 0; i < hw; ++i) {
                  const double dy = static_cast<double>(dy_nc[i]);
                  const double xmu = static_cast<double>(x_nc[i]) - mean_d;
                  dx_nc[i] =
                      static_cast<T>(w_invstd * (dy - mean_dy - xmu * dot_p));
                }
              }
            } else {
              // Eval mode: running stats are treated as constants.
              for (int64_t batch = 0; batch < n; ++batch) {
                const int64_t base = (batch * c + ch) * hw;
                const T *dy_nc = dy_ptr + base;
                T *dx_nc = dx_ptr + base;
                for (int64_t i = 0; i < hw; ++i) {
                  dx_nc[i] =
                      static_cast<T>(static_cast<double>(dy_nc[i]) * w_invstd);
                }
              }
            }
          }
        }
      },
      "CPU BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCHNORM_KERNEL
