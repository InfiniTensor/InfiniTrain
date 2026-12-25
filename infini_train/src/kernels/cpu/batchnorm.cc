#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

float ReadElemAsFloat(const std::shared_ptr<Tensor> &tensor, int64_t idx) {
  switch (tensor->Dtype()) {
    case DataType::kFLOAT32:
      return static_cast<const float *>(tensor->DataPtr())[idx];
    case DataType::kFLOAT16:
      return static_cast<float>(
          static_cast<const FP16 *>(tensor->DataPtr())[idx]);
    case DataType::kBFLOAT16:
      return static_cast<float>(
          static_cast<const BF16 *>(tensor->DataPtr())[idx]);
    case DataType::kFLOAT64:
      return static_cast<float>(
          static_cast<const double *>(tensor->DataPtr())[idx]);
    default:
      LOG(FATAL) << "Unsupported BatchNorm2d param/buffer dtype: "
                 << static_cast<int>(tensor->Dtype());
      return 0.0f;
  }
}

void WriteElemFromDouble(const std::shared_ptr<Tensor> &tensor, int64_t idx,
                         double val) {
  switch (tensor->Dtype()) {
    case DataType::kFLOAT32:
      static_cast<float *>(tensor->DataPtr())[idx] = static_cast<float>(val);
      break;
    case DataType::kFLOAT16:
      static_cast<FP16 *>(tensor->DataPtr())[idx] =
          FP16(static_cast<float>(val));
      break;
    case DataType::kBFLOAT16:
      static_cast<BF16 *>(tensor->DataPtr())[idx] =
          BF16(static_cast<float>(val));
      break;
    case DataType::kFLOAT64:
      static_cast<double *>(tensor->DataPtr())[idx] = val;
      break;
    default:
      LOG(FATAL) << "Unsupported BatchNorm2d buffer/grad dtype: "
                 << static_cast<int>(tensor->Dtype());
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t n_batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t height = dims[2];
  const int64_t width = dims[3];
  const int64_t hw = height * width;
  const int64_t m_count = n_batch * hw;
  CHECK_GT(channels, 0);
  CHECK_GT(m_count, 0);
  if (training && running_var != nullptr) {
    CHECK_GT(m_count, 1)
        << "BatchNorm2d requires more than 1 value per channel in training";
  }
  if (!training) {
    CHECK_NE(running_mean, nullptr);
    CHECK_NE(running_var, nullptr);
  }
  if (weight) {
    CHECK_EQ(weight->Dims().size(), 1);
    CHECK_EQ(weight->Dims()[0], channels);
  }
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], channels);
  }
  if (running_mean) {
    CHECK_EQ(running_mean->Dims().size(), 1);
    CHECK_EQ(running_mean->Dims()[0], channels);
  }
  if (running_var) {
    CHECK_EQ(running_var->Dims().size(), 1);
    CHECK_EQ(running_var->Dims()[0], channels);
  }

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  auto save_mean = std::make_shared<Tensor>(
      std::vector<int64_t>{channels}, DataType::kFLOAT32, input->GetDevice());
  auto save_invstd = std::make_shared<Tensor>(
      std::vector<int64_t>{channels}, DataType::kFLOAT32, input->GetDevice());

  float *mean_ptr = static_cast<float *>(save_mean->DataPtr());
  float *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());

#pragma omp parallel for
        for (int64_t c = 0; c < channels; ++c) {
          float mean_c = 0.0f;
          float invstd_c = 1.0f;

          if (training) {
            double sum = 0.0;
            for (int64_t n = 0; n < n_batch; ++n) {
              const T *plane = in_ptr + (n * channels + c) * hw;
              for (int64_t idx = 0; idx < hw; ++idx) {
                sum +=
                    static_cast<double>(common::cpu::Cast<float>(plane[idx]));
              }
            }
            const double mean_d = sum / static_cast<double>(m_count);

            double sq_diff_sum = 0.0;
            for (int64_t n = 0; n < n_batch; ++n) {
              const T *plane = in_ptr + (n * channels + c) * hw;
              for (int64_t idx = 0; idx < hw; ++idx) {
                const double diff =
                    static_cast<double>(common::cpu::Cast<float>(plane[idx])) -
                    mean_d;
                sq_diff_sum += diff * diff;
              }
            }
            const double var_biased_d =
                sq_diff_sum / static_cast<double>(m_count);
            mean_c = static_cast<float>(mean_d);
            invstd_c = static_cast<float>(
                1.0 / std::sqrt(var_biased_d + static_cast<double>(eps)));

            if (running_mean != nullptr && running_var != nullptr) {
              const double mom = static_cast<double>(momentum);
              const double rm_old =
                  static_cast<double>(ReadElemAsFloat(running_mean, c));
              const double rv_old =
                  static_cast<double>(ReadElemAsFloat(running_var, c));
              const double var_unbiased_d =
                  (m_count > 1)
                      ? (sq_diff_sum / static_cast<double>(m_count - 1))
                      : var_biased_d;
              WriteElemFromDouble(running_mean, c,
                                  (1.0 - mom) * rm_old + mom * mean_d);
              WriteElemFromDouble(running_var, c,
                                  (1.0 - mom) * rv_old + mom * var_unbiased_d);
            }
          } else {
            mean_c = ReadElemAsFloat(running_mean, c);
            const float rv = ReadElemAsFloat(running_var, c);
            invstd_c = 1.0f / std::sqrt(rv + eps);
          }

          mean_ptr[c] = mean_c;
          invstd_ptr[c] = invstd_c;

          const float gamma = weight ? ReadElemAsFloat(weight, c) : 1.0f;
          const float beta = bias ? ReadElemAsFloat(bias, c) : 0.0f;
          const float scale = gamma * invstd_c;
          const float shift = beta - mean_c * scale;

          for (int64_t n = 0; n < n_batch; ++n) {
            const T *in_plane = in_ptr + (n * channels + c) * hw;
            T *out_plane = out_ptr + (n * channels + c) * hw;
#pragma omp simd
            for (int64_t idx = 0; idx < hw; ++idx) {
              const float x = common::cpu::Cast<float>(in_plane[idx]);
              out_plane[idx] = common::cpu::Cast<T>(x * scale + shift);
            }
          }
        }
      },
      "CPU BatchNorm2dForward");

  return {output, save_mean, save_invstd, 0};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training,
                    bool need_input_grad, bool need_weight_grad,
                    bool need_bias_grad, float eps, int forward_cudnn_bn_mode) {
  (void)eps;
  (void)forward_cudnn_bn_mode;
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK(grad_output->Dims() == dims);
  const int64_t n_batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t m_count = n_batch * hw;

  std::shared_ptr<Tensor> grad_input =
      need_input_grad ? std::make_shared<Tensor>(dims, grad_output->Dtype(),
                                                 grad_output->GetDevice())
                      : nullptr;
  const DataType param_dtype = weight ? weight->Dtype() : grad_output->Dtype();
  std::shared_ptr<Tensor> grad_weight =
      need_weight_grad
          ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     param_dtype, grad_output->GetDevice())
          : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      need_bias_grad
          ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     param_dtype, grad_output->GetDevice())
          : nullptr;

  const float *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *invstd_ptr = static_cast<const float *>(save_invstd->DataPtr());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {grad_output->Dtype(), input->Dtype()},
      [&]<typename TGrad, typename TIn>() {
        const TIn *in_ptr = static_cast<const TIn *>(input->DataPtr());
        const TGrad *go_ptr =
            static_cast<const TGrad *>(grad_output->DataPtr());
        TGrad *gi_ptr =
            grad_input ? static_cast<TGrad *>(grad_input->DataPtr()) : nullptr;

#pragma omp parallel for
        for (int64_t c = 0; c < channels; ++c) {
          const double mean_c = static_cast<double>(mean_ptr[c]);
          const double invstd_c = static_cast<double>(invstd_ptr[c]);
          const double gamma =
              weight ? static_cast<double>(ReadElemAsFloat(weight, c)) : 1.0;

          double sum_dy = 0.0;
          double dot_p = 0.0;
          for (int64_t n = 0; n < n_batch; ++n) {
            const TIn *in_plane = in_ptr + (n * channels + c) * hw;
            const TGrad *go_plane = go_ptr + (n * channels + c) * hw;
            for (int64_t idx = 0; idx < hw; ++idx) {
              const double dy =
                  static_cast<double>(common::cpu::Cast<float>(go_plane[idx]));
              const double x =
                  static_cast<double>(common::cpu::Cast<float>(in_plane[idx]));
              sum_dy += dy;
              dot_p += dy * (x - mean_c);
            }
          }

          if (need_bias_grad) {
            WriteElemFromDouble(grad_bias, c, sum_dy);
          }
          if (need_weight_grad) {
            WriteElemFromDouble(grad_weight, c, dot_p * invstd_c);
          }

          if (need_input_grad) {
            if (training) {
              const double inv_m = 1.0 / static_cast<double>(m_count);
              const double k_coeff = dot_p * invstd_c * invstd_c * inv_m;
              const double grad_mean = sum_dy * inv_m;
              const double scale = gamma * invstd_c;
              for (int64_t n = 0; n < n_batch; ++n) {
                const TIn *in_plane = in_ptr + (n * channels + c) * hw;
                const TGrad *go_plane = go_ptr + (n * channels + c) * hw;
                TGrad *gi_plane = gi_ptr + (n * channels + c) * hw;
#pragma omp simd
                for (int64_t idx = 0; idx < hw; ++idx) {
                  const double dy = static_cast<double>(
                      common::cpu::Cast<float>(go_plane[idx]));
                  const double x = static_cast<double>(
                      common::cpu::Cast<float>(in_plane[idx]));
                  const double dx =
                      (dy - grad_mean - (x - mean_c) * k_coeff) * scale;
                  gi_plane[idx] =
                      common::cpu::Cast<TGrad>(static_cast<float>(dx));
                }
              }
            } else {
              const float scale = static_cast<float>(gamma * invstd_c);
              for (int64_t n = 0; n < n_batch; ++n) {
                const TGrad *go_plane = go_ptr + (n * channels + c) * hw;
                TGrad *gi_plane = gi_ptr + (n * channels + c) * hw;
#pragma omp simd
                for (int64_t idx = 0; idx < hw; ++idx) {
                  const float dy = common::cpu::Cast<float>(go_plane[idx]);
                  gi_plane[idx] = common::cpu::Cast<TGrad>(dy * scale);
                }
              }
            }
          }
        }
      },
      "CPU BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias, 0};
}

namespace {

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dForwardDispatch(std::shared_ptr<Tensor> input,
                           std::shared_ptr<Tensor> weight,
                           std::shared_ptr<Tensor> bias,
                           std::shared_ptr<Tensor> running_mean,
                           std::shared_ptr<Tensor> running_var, bool training,
                           float momentum, float eps) {
  return BatchNorm2dForward(input, weight, bias, running_mean, running_var,
                            training, momentum, eps);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, int>
BatchNorm2dBackwardDispatch(std::shared_ptr<Tensor> input,
                            std::shared_ptr<Tensor> grad_output,
                            std::shared_ptr<Tensor> weight,
                            std::shared_ptr<Tensor> save_mean,
                            std::shared_ptr<Tensor> save_invstd, bool training,
                            bool need_input_grad, bool need_weight_grad,
                            bool need_bias_grad, float eps,
                            int forward_cudnn_bn_mode) {
  return BatchNorm2dBackward(input, grad_output, weight, save_mean, save_invstd,
                             training, need_input_grad, need_weight_grad,
                             need_bias_grad, eps, forward_cudnn_bn_mode);
}

}  // namespace

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name##Dispatch)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCHNORM_KERNEL
